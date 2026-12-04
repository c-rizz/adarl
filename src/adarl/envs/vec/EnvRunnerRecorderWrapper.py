from __future__ import annotations
import adarl.utils.utils
import gymnasium as gym
import cv2
import os
import time
import adarl.utils.dbg.ggLog as ggLog
import numpy as np
from vidgear.gears import WriteGear
import math
import adarl.utils.session
from adarl.utils.utils import puttext_cv, masked_assign, to_string_tensor
from typing import Callable, Optional, Any, Mapping
import h5py
import lzma
import pickle
from adarl.utils.tensor_trees import flatten_tensor_tree, map_tensor_tree, stack_tensor_tree, is_all_bounded, is_all_finite, TensorTree
import torch as th
import adarl.utils.tensor_trees as tt
from typing_extensions import override
from adarl.envs.vec.EnvRunnerInterface import EnvRunnerInterface, ObsType
from adarl.envs.vec.EnvRunnerWrapper import EnvRunnerWrapper
import adarl.utils.dbg.dbg_img
import adarl.utils.dbg.dbg_img as dbg_img 
from adarl.utils.spaces import get_space_labels
from adarl.envs.vec.BaseVecEnv import BaseVecEnv
import hdf5plot.save
import adarl.utils.spaces as spaces
from adarl.utils.base_utils import record_time, record_region_end, record_region_start

class EnvRunnerRecorderWrapper(EnvRunnerWrapper[ObsType]):
    def __init__(self,  runner : EnvRunnerInterface[ObsType],
                        fps : float,
                        outFolder : str,
                        env_index : int,
                        saveBestEpisodes = False,
                        saveFrequency_ep = 1,
                        vec_obs_keys : list[str] | str | None = None,
                        vec_obs_key : str | None = None,
                        overlay_text_func : Optional[Callable[[Any,Any,Any,Any,Any,dict,dict],str]] = None,
                        overlay_text_xy = (0.05,0.05),
                        overlay_text_height = 0.04,
                        overlay_text_color_rgb = (20,20,255),
                        use_global_ep_count = True,
                        record_infoobs = True,
                        record_video = True,
                        publish : bool = False,
                        stream : bool = False,
                        override_obs_labels : Mapping[str, list[str]] | None = None):
        super().__init__(runner=runner)
        if stream:
            adarl.utils.dbg.dbg_img.helper.enable_web_dbg(True)
        self._publish_imgs = publish
        self._env_idx = env_index
        self._use_global_ep_count = use_global_ep_count
        self._outFps = fps
        self._frameRepeat = 1
        if fps < 30:
            self._frameRepeat = int(math.ceil(30/fps))
            self._outFps = fps*self._frameRepeat
        self._imgBuffer = []
        self._record_infoobs = record_infoobs
        self._record_video = record_video
        if vec_obs_key is not None:
            if vec_obs_keys is not None:
                raise ValueError("Pass either vec_obs_keys or vec_obs_key, not both")
            vec_obs_keys = [vec_obs_key]
        elif isinstance(vec_obs_keys, str):
            vec_obs_keys = [vec_obs_keys]
        self._vec_obs_keys : list[str] = list(vec_obs_keys) if vec_obs_keys is not None else []
        self._vecobs_buffer : dict[str, list] = {k: [] for k in self._vec_obs_keys}
        if override_obs_labels is not None:
            self._vecobs_labels = override_obs_labels
        else:
            self._vecobs_labels : Mapping[str, np.ndarray|list[str]] = get_space_labels(self._runner.single_observation_space)
        self._vecBuffer : dict[str, list] = {"action":[], "reward":[], "terminated":[], "truncated":[]}
        self._infoBuffer : list[dict] = []
        self._extra_info_buffer : list[dict] = [] # extra info that comes from outside via add_to_info
        self._outFolder = outFolder
        self._saveBestEpisodes = saveBestEpisodes
        self._saveFrequency_ep = saveFrequency_ep
        self._bestReward = float("-inf")
        self._tot_vstep_counter = 0
        rewards_num = spaces.get_1d_space_size(self._runner.single_reward_space)
        self._ep_counts = th.zeros((self.num_envs,), device=runner.th_device, dtype=th.long)
        self._ep_rewards = th.zeros((self.num_envs,rewards_num), device=runner.th_device, dtype=th.float32)
        self._ep_step_counts = th.zeros((self.num_envs,), device=runner.th_device, dtype=th.long)

        self._overlay_text_func = overlay_text_func
        self._overlay_text_xy = overlay_text_xy
        self._overlay_text_height = overlay_text_height
        self._overlay_text_color_bgr = overlay_text_color_rgb[2],overlay_text_color_rgb[1],overlay_text_color_rgb[0]
        self._last_saved_ep = float("-inf")
        self._saved_eps_count = 0
        self._saved_best_eps_count = 0
        self._stored_frames = 0

        space_labels = get_space_labels(self._runner.info_space)
        def to_np(t):
            if t is not None:
                if isinstance(t, th.Tensor):
                    return t.detach().cpu().numpy()
                elif isinstance(t, np.ndarray):
                    if t.dtype == np.dtypes.ObjectDType:
                        return None
                        types = np.vectorize(type)(t) # for debugging
                        if not np.all(types == str):
                            ggLog.warn(f"Failed to interpret info label of type object ndarray: {t}")
                            return None
                    return t
                else:
                    raise RuntimeError(f"Unsupported type for info labels: {type(t)}")
            else:
                return None
        self._info_labels_np = map_tensor_tree(space_labels, to_np)

        self.add_on_ep_end_callback(self._on_ep_end) # Using a callback is necessary to catch also the autoresets

        os.makedirs(self._outFolder, exist_ok=True)
        os.makedirs(self._outFolder+"/best", exist_ok=True)

    def _record_step(self, obs, action, info, reward, terminated, truncated):
        record_region_start("EnvRunnerRecorderWrapper _record_step")
        if self._record_video:
            imgs = self._runner.get_ui_renderings()[0]
        else:
            imgs = None
        record_time("EnvRunnerRecorderWrapper got renderings")
        def _snapshot_env(tensor):
            """This env's slice, as a copy: indexing gives a view, and the buffers behind these are
            free to be reused by later steps, while the recording is only written out at the end of
            the episode. Everything recorded today happens to be freshly allocated each step, so a view
            would survive, but nothing enforces that and a stale recording fails silently."""
            if tensor is None:
                return None
            element = tensor[self._env_idx]
            return element.clone() if isinstance(element, th.Tensor) else element
        obs, action, info, reward, terminated, truncated, img = map_tensor_tree((obs, action, info, reward, terminated, truncated, imgs),
                                                                           _snapshot_env)
        if self._record_video and self._publish_imgs:
            dbg_img.helper.publishDbgImg("render", img_callback=lambda: img)
        if isinstance(action, th.Tensor):
            action = action.cpu()
        action = np.array(action)
        self._update_buffers(img, obs, action, reward, terminated, truncated, info)
        record_region_end("EnvRunnerRecorderWrapper _record_step")
        # ggLog.info(f"recorded step: action = {action}, stored_steps = {self._stored_frames}")

    def add_to_extra_info(self, info : dict):
        """Add info to the extra info dict of the last step"""
        self._extra_info_buffer[-1].update(info)

    @override
    def step(self, actions):
        # record_region_start("EnvRunnerRecorderWrapper.step")
        # ggLog.info(f"rec.step()")
        self._ep_step_counts += 1
        self._tot_vstep_counter += 1
        vstep_ret_tuple =  self._runner.step(actions)
        # record_time("EnvRunnerRecorderWrapper subenv stepped")
        # record_time("EnvRunnerRecorderWrapper stepped subenv")
        self._ep_rewards += vstep_ret_tuple[2].view(-1, self._ep_rewards.shape[1])
        ep_count = adarl.utils.session.default_session.run_info["collected_episodes"].value if self._use_global_ep_count else  self._ep_counts[self._env_idx]
        if self._may_episode_be_saved(ep_count):
            # ggLog.info(f"Recording step (ep_count={ep_count}, freq={self._saveFrequency_ep}), pub={self._publish_imgs}, sbest={self._saveBestEpisodes}")
            (consequent_observations, next_start_observations,
                rewards, terminateds, truncateds, consequent_infos,
                next_start_infos, reinit_dones) = vstep_ret_tuple
            
            # if reinit_dones:
            #     # Then, a reset just happened; action, terminated and truncated are invalid
            #     actions, terminateds, truncateds = None,None,None

            # If the episode just started (i.e. reinit_done == True), we must save next_start instead of consequent, as
            # the buffers have just been flushed in the _on_ep_end callback.
            # In all other cases next_start==consequent
            # So we can simply always save next_start
            self._record_step(next_start_observations, actions, next_start_infos, rewards, terminateds, truncateds)
        # record_time("EnvRunnerRecorderWrapper step end")
        # record_region_end("EnvRunnerRecorderWrapper.step")
        return vstep_ret_tuple

    @override
    def reset(self, seed = None, options = {}) -> tuple[ObsType, TensorTree[th.Tensor]]:
        # ggLog.info(f"rec.reset()")
        obss, infos = super().reset(seed=seed, options=options)
        self._on_ep_end(envs_ended_mask=th.ones((self.num_envs,), dtype=th.bool, device=self._runner.th_device), # we consider that all envs ended, so that the episode buffers are flushed and the episode is saved if needed
                        last_observations = None,
                        last_actions = None,
                        last_infos = None,
                        last_rewards = None,
                        last_terminateds = None, 
                        last_truncateds = None)
        ep_count = adarl.utils.session.default_session.run_info["collected_episodes"].value if self._use_global_ep_count else  self._ep_counts[self._env_idx]
        if self._may_episode_be_saved(ep_count):
            self._record_step(obs = obss, action = None, info = infos, reward=None, terminated=None, truncated=None)
        return obss, infos

    def _update_buffers(self, img, obs, action, reward, terminated, truncated, info):
        self._imgBuffer.append(img)
        self._update_vecbuffer(obs, action, reward, terminated, truncated)
        self._infoBuffer.append(info)
        self._extra_info_buffer.append({})
        self._stored_frames += 1

    def _update_vecbuffer(self, obs, action, reward, terminated, truncated):
        for key in self._vec_obs_keys:
            self._vecobs_buffer[key].append(obs[key])
        if self._stored_frames > 0: # at step 0 these are invalid
            self._vecBuffer["action"].append(action)
            self._vecBuffer["reward"].append(reward)
            self._vecBuffer["terminated"].append(terminated)
            self._vecBuffer["truncated"].append(truncated)


    def _writeVideo(self, outFilename : str, imgs : list[th.Tensor | None], vecs, infos, extra_infos):
        if len(imgs)>0:
            ggLog.info(f"RecorderGymWrapper: saving video #{self._saved_eps_count} of {len(imgs)} frames to "+outFilename)
            #outFile = self._outVideoFile+str(self._episodeCounter).zfill(9)
            npimgs = [t.cpu().numpy() if t is not None else None for t in imgs]
            if not outFilename.endswith(".mp4"):
                outFilename+=".mp4"
            in_resolution_wh = None
            goodImg = None
            for npimg in npimgs:
                if npimg is not None and npimg.size != 0: # a zero-sized frame is as unusable as a missing one
                    goodImg = npimg
                    break
            if goodImg is None:
                ggLog.warn("RecorderGymWrapper: No valid images in framebuffer, will not write video")
                return
            in_resolution_wh = (goodImg.shape[1], goodImg.shape[0]) # npimgs are hwc
            height = in_resolution_wh[1]
            minheight = 360
            if height<minheight:
                height = minheight
            out_resolution_wh = [int(height/in_resolution_wh[1]*in_resolution_wh[0]), height]
            if out_resolution_wh[0] % 2 != 0:
                out_resolution_wh[0] += 1
            # ggLog.info(f"in_size = {goodImg.shape}")
            # ggLog.info(f"out_resolution_wh = {out_resolution_wh}")
            
            output_params = {   "-c:v": "libx264",
                                "-crf": 23,
                                "-profile:v":
                                "baseline",
                                "-input_framerate":self._outFps,
                                "-disable_force_termination" : True,
                                "-level" : 3.0,
                                "-pix_fmt" : "yuv420p"} 
            writer = WriteGear(output=outFilename, logging=False, **output_params)
            for i in range(len(npimgs)):
                npimg = npimgs[i]
                info = infos[i]
                extra_info = extra_infos[i]
                if npimg is None:
                    npimg = np.zeros_like(goodImg)
                npimg = cv2.resize(npimg,dsize=out_resolution_wh,interpolation=cv2.INTER_NEAREST)
                npimg = self._preproc_frame(npimg)
                if self._overlay_text_func is not None:
                    if self._vec_obs_keys:
                        vecobs = {k: self._vecobs_buffer[k][i] for k in self._vec_obs_keys}
                    else:
                        vecobs = None
                    if i == 0:
                        action, reward, terminated, truncated = None, None, None, None
                    else:
                        action = vecs["action"][i-1]
                        reward = vecs["reward"][i-1]
                        terminated = vecs["terminated"][i-1]
                        truncated = vecs["truncated"][i-1]
                    text = self._overlay_text_func(vecobs, action, reward, terminated, truncated, info, extra_info)
                    puttext_cv(npimg, text,
                                origin = (int(npimg.shape[1]*self._overlay_text_xy[0]), int(npimg.shape[0]*self._overlay_text_xy[1])),
                                rowheight = int(npimg.shape[0]*self._overlay_text_height),
                                fontScale = 1.0,
                                color = self._overlay_text_color_bgr)
                for _ in range(self._frameRepeat):
                    writer.write(npimg)
            writer.close()
        
    def _write_unstacked_thtree(self, out_filename, thtree, labels = None):
        thtree = tt.map_tensor_tree(thtree, lambda t: th.as_tensor(t).detach())
        thtree = tt.stack_tensor_tree(thtree)
        nptree = tt.map_tensor_tree(thtree, lambda t: t.cpu().numpy())
        hdf5plot.save.save_dict(out_filename+".hdf5", nptree, labels)

    def _restructure_vecbuffers(self, vecbuffer):
        d = {}
        for k,v in vecbuffer.items():
            if len(v) == 0:
                continue
            try:
                # we now have a list of observations (or actions, rewards, ...), make the list into batched obs
                v = map_tensor_tree(v, lambda t: th.as_tensor(t).detach().cpu()) # make it a tensor if it isnt
                v = stack_tensor_tree(src_trees=v)
                d[k] = v
            except TypeError as e:
                raise RuntimeError(f"Error saving {k}, type={type(v)}, exception={adarl.utils.utils.exc_to_str(e)}")
        d = flatten_tensor_tree(d) # flatten in case we have complex observations
        d = {(k if isinstance(k,str) else ".".join(k)):v for k,v in d.items()} # flatten the keys
        print(f"restructure_vecbuffers: restructured vecbuffer keys&sizes = "+str({k: v.shape if isinstance(v, th.Tensor) else None for k,v in d.items()}))
        nptree = tt.map_tensor_tree(d, lambda t: t.cpu().numpy())
        return nptree
    
    def _save_restructured_vecbuffers(self, out_filename, vecbuffer, vecbuffer_labels={}):
        try:
            hdf5plot.save.save_dict(out_filename+".hdf5",
                                    self._restructure_vecbuffers(vecbuffer),
                                    vecbuffer_labels)
        except Exception as e:
            raise RuntimeError(f"Error saving vecbuffer to {out_filename}, exception={adarl.utils.utils.exc_to_str(e)}")

    # def _write_vecbuffer(self, out_filename, vecbuffer, vecbuffer_labels={}):
    #     out_filename += ".hdf5"
    #     # ggLog.info(f"writing buffer {vecbuffer}")
    #     try:
    #         with h5py.File(out_filename, "w") as f:
    #             # loop through obs keys, action, reward, terminated, truncation
    #             for k,v in vecbuffer.items():
    #                 if len(v) == 0:
    #                     continue
    #                 try:
    #                     # we now have a list of observations (or actions, rewards, ...), make the list into batched obs
    #                     v = map_tensor_tree(v, lambda t: th.as_tensor(t).detach().cpu()) # make it a tensor if it isnt
    #                     v = stack_tensor_tree(src_trees=v)
    #                     v = flatten_tensor_tree(v) # flatten in case we have complex observations
    #                     for sk,sv in v.items():
    #                         f.create_dataset(f"{k}.{sk}", data=sv)
    #                 except TypeError as e:
    #                     raise RuntimeError(f"Error saving {k}, type={type(v)}, exception={adarl.utils.utils.exc_to_str(e)}")
    #     except Exception as e:
    #         raise RuntimeError(f"Error saving vecbuffer to {out_filename}, exception={adarl.utils.utils.exc_to_str(e)}")


    def _saveLastEpisode(self, filename : str):
        record_region_start("EnvRunnerRecorderWrapper _saveLastEpisode")
        # ggLog.info(f"rec._saveLastEpisode() filename={filename}")
        if len(self._imgBuffer) > 1:
            if self._record_video:
                self._writeVideo(filename,self._imgBuffer, self._vecBuffer, self._infoBuffer, self._extra_info_buffer)
            if self._record_infoobs:
                self._save_restructured_vecbuffers(filename, {**self._vecobs_buffer, **self._vecBuffer}, self._vecobs_labels)
                self._write_unstacked_thtree(filename+"_info",self._infoBuffer, self._info_labels_np)
            self._saved_eps_count += 1
        record_region_end("EnvRunnerRecorderWrapper _saveLastEpisode")
        
        

    def _preproc_frame(self, img_hwc):
        # ggLog.info(f"raw frame shape = {img_hwc.shape}")
        if img_hwc.dtype == np.float32:
            img_hwc = (img_hwc*255).astype(dtype=np.uint8, copy=False)
        if img_hwc.dtype == np.int32 or img_hwc.dtype == np.int64:
            img_hwc = img_hwc.astype(dtype=np.uint8, copy=False)

        if len(img_hwc.shape) not in [2,3] or img_hwc.shape[2] not in [1,3] or img_hwc.dtype != np.uint8:
            raise RuntimeError(f"Unsupported image format, dtpye={img_hwc.dtype}, shape={img_hwc.shape}")
        
        if len(img_hwc.shape) == 2:
            img_hwc = np.expand_dims(img_hwc,axis=2)
        if img_hwc.shape[2] == 1:
            img_hwc = np.repeat(img_hwc,3,axis=2)
        
        # ggLog.info(f"Preproc frame shape = {img_whc.shape}")

        if img_hwc.shape[1]<256:
            shape_wh = (256,int(256/img_hwc.shape[0]*img_hwc.shape[1]))
            img_hwc = cv2.resize(img_hwc,dsize=shape_wh,interpolation=cv2.INTER_NEAREST)

        # bgr -> rgb
        img_hwc[:,:,[0,1,2]] = img_hwc[:,:,[2,1,0]]
        
        return img_hwc

    def _may_episode_be_saved(self, ep_count):
        return self._saveBestEpisodes or (self._saveFrequency_ep>0 and ep_count % self._saveFrequency_ep == 0) or self._publish_imgs

    def _on_ep_end(self,    envs_ended_mask : th.Tensor,
                            last_observations : ObsType,
                            last_actions : th.Tensor | None,
                            last_infos : TensorTree[th.Tensor],
                            last_rewards : th.Tensor,
                            last_terminateds : th.Tensor, 
                            last_truncateds : th.Tensor):
        record_region_start("EnvRunnerRecorderWrapper _on_ep_end")
        # ggLog.info(f"rec._on_ep_end() envs_ended_mask={envs_ended_mask}")
        ep_count = adarl.utils.session.default_session.run_info["collected_episodes"].value if self._use_global_ep_count else  self._ep_counts[self._env_idx]
        run_id = adarl.utils.session.default_session.run_info["run_id"]
        tot_ep_reward = self._ep_rewards[self._env_idx].sum()
        env_ended = envs_ended_mask[self._env_idx].item()
        if self._may_episode_be_saved(ep_count) and env_ended and self._stored_frames > 1:
            # ggLog.info(f"maybe Saving episode {ep_count} with reward {tot_ep_reward}")
            # Episode with at least a full step finishing
            if self._stored_frames!=self._ep_step_counts[self._env_idx]+1:
                ggLog.info(f"EnvRunnerRecorderWrapper._on_ep_end: terminating due to auto reset, term={last_terminateds[self._env_idx]}, trunc={last_truncateds[self._env_idx]}, stored_frames={self._stored_frames}, ep_step_count={self._ep_step_counts[self._env_idx]}")
                # The if is needed to distinguish between an autoreset and a normal reset
                # If the two counters are different we are in the middle of a step, we are in an autoreset
                # If they are the same we are in a reset triggered from the outside
                # In this case do not save the last obs/action/etcetera, they have already been saved in the last step
                self._record_step(last_observations, last_actions, last_infos, last_rewards, last_terminateds, last_truncateds)
            else:
                ggLog.info(f"EnvRunnerRecorderWrapper._on_ep_end: terminating due to external reset")
            step_count = adarl.utils.session.default_session.run_info["collected_steps"].value if self._use_global_ep_count else  self._tot_vstep_counter*self.num_envs
            fname = f"ep_{run_id}_{self._saved_eps_count}_{ep_count:09d}_{step_count:010d}_{tot_ep_reward:09.9g}"
            if self._saveBestEpisodes and tot_ep_reward > self._bestReward:
                if self._saveBestEpisodes:
                    self._saveLastEpisode(f"{self._outFolder}/best/{fname}")            
                    self._saved_best_eps_count += 1
            if ep_count - self._last_saved_ep >= max(self._saveFrequency_ep,1) and self._stored_frames > 1:
                self._saveLastEpisode(f"{self._outFolder}/{fname}")
                self._last_saved_ep = ep_count

        if self._saveBestEpisodes and tot_ep_reward>self._bestReward and env_ended:
            self._bestReward = tot_ep_reward
        self._ep_rewards[envs_ended_mask] = 0.0
        self._ep_step_counts[envs_ended_mask] = 0
        self._ep_counts[envs_ended_mask] = 0

        if env_ended:
            self._imgBuffer = []
            self._vecBuffer = {"action":[], "reward":[], "terminated":[], "truncated":[]}
            self._vecobs_buffer = {k: [] for k in self._vec_obs_keys}
            self._infoBuffer = []
            self._extra_info_buffer = []
            self._stored_frames = 0
        record_region_end("EnvRunnerRecorderWrapper _on_ep_end")
        

    def close(self):
        # ggLog.info(f"self._outFolder = {self._outFolder}")
        # self._saveLastEpisode(self._outFolder+(f"/ep_{self._episodeCounter}".zfill(6)+f"_{self._epReward}.mp4"))
        ep_count = adarl.utils.session.default_session.run_info["collected_episodes"].value if self._use_global_ep_count else  self._ep_counts[self._env_idx]
        if ep_count - self._last_saved_ep >= max(self._saveFrequency_ep,1) and self._stored_frames > 1:
            run_id = adarl.utils.session.default_session.run_info["run_id"]
            step_count = adarl.utils.session.default_session.run_info["collected_steps"].value if self._use_global_ep_count else  self._tot_vstep_counter*self.num_envs
            tot_ep_reward = self._ep_rewards[self._env_idx].sum()
            fname = f"ep_{run_id}_{ep_count:09d}_{step_count:010d}_{tot_ep_reward:09.9g}_{self._saved_eps_count}"
            self._saveLastEpisode(f"{self._outFolder}/{fname}")
            # close() runs again from __del__, after an explicit close: the episode must not be saved twice
            self._last_saved_ep = ep_count
        return self._runner.close()

    # def setSaveAllEpisodes(self, enable : bool, disable_after_one_episode : bool = False):
    #     self._saveAllEpisodes = enable
    #     self._disableAfterEp = disable_after_one_episode


    def get_base_env(self) -> BaseVecEnv[ObsType]:
        """Get the underlying adarl base environment

        Returns
        -------
        BaseEnv
            The adarl.BaseEnv object.
        """
        return self._runner.get_base_env()