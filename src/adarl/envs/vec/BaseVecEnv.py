from __future__ import annotations
from abc import ABC, abstractmethod
import adarl.utils.spaces as spaces
import math
import numpy as np
import torch as th
from typing import final, TypeVar, Mapping, Generic
from gymnasium.vector.utils import batch_space
import adarl.utils.dbg.ggLog as ggLog
from adarl.utils.utils import masked_assign, thtens
from typing import Tuple, Union
import sys

State = Mapping[Union[str, Tuple[str,...]], th.Tensor]
Observation = TypeVar("Observation", bound=Mapping[Union[str, Tuple[str,...]], th.Tensor])
Action = th.Tensor

class BaseVecEnv(ABC, Generic[Observation]):
    def __init__(self,  num_envs : int,
                        single_action_space : spaces.gym_spaces.Space,
                        single_observation_space : spaces.gym_spaces.Space,
                        single_state_space : spaces.gym_spaces.Space,
                        info_space : spaces.gym_spaces.Space,
                        th_device : th.device,
                        single_reward_space = spaces.gym_spaces.Box(low=np.array([float("-inf")]), high=np.array([float("+inf")]), dtype=np.float32),
                        metadata = {},
                        max_episode_steps : int | th.Tensor = 1000,
                        max_possible_episode_steps : int = 1000,
                        seed : int = 0,
                        obs_dtype : th.dtype = th.float32,
                        build_and_initialize_ep : bool = False):
        self.num_envs = num_envs
        self._input_seed = seed
        self._rng = th.Generator(device=th_device)
        self._rng.manual_seed(seed)
        self._rng_cpu = th.Generator(device="cpu")
        self._rng_cpu.manual_seed(int(th.randint(0,1000_000_000,(1,),generator=self._rng, device=th_device).item()))
        self._th_device = th_device
        self._obs_dtype = obs_dtype
        self.single_action_space = single_action_space
        self.single_observation_space = single_observation_space
        self.single_state_space = single_state_space
        self.single_reward_space = single_reward_space
        self.info_space = info_space
        self.vec_action_space = batch_space(single_action_space, n=num_envs) if single_action_space is not None else None
        self.vec_observation_space = batch_space(single_observation_space, n=num_envs) if single_observation_space is not None else None
        self.vec_state_space = batch_space(single_state_space, n=num_envs) if single_state_space is not None else None
        self.vec_reward_space = batch_space(single_reward_space, n=num_envs) if single_reward_space is not None else None

        self.metadata = metadata
        if isinstance(max_episode_steps, (int, float)):
            max_episode_steps = th.full(fill_value=max_episode_steps, size=(num_envs,),dtype=th.long, device=th_device)
        self._max_ep_steps = max_episode_steps
        self._max_possible_episode_steps = max_possible_episode_steps
        self._tot_step_counter = 0
        self._th_tot_step_counter = th.as_tensor(0, dtype=th.long, device=th_device)
        self._ep_step_counter = th.zeros(size=(num_envs,), device=th_device, dtype=th.long)
        self._ep_counter = th.full(size=(num_envs,), fill_value=-1, device=th_device, dtype=th.long)
        self._tot_init_counter = 0
        self._init_counter_since_reset = 0
        self._vstep_counter_since_reset = 0
        self._no_envs = th.zeros((self.num_envs,), dtype=th.bool, device=th_device)
        self._all_envs = th.ones((self.num_envs,), dtype=th.bool, device=th_device)

        if build_and_initialize_ep:
            self._build()
            self.initialize_episodes()

    def initialize_episodes(self, vec_mask : th.Tensor | None = None, options : dict = {}):
        """ Initialize the specified environments to an initial state. Internally it calls self._initialize_episodes().
            It also increments the proper counters (self._ep_counter).
            This method must not be overridden in the environment definition. Override _initialize_episodes() instead.

        Parameters
        ----------
        vec_mask : th.Tensor | None, optional
            Boolean tensor of shape (num_envs,) indicating which vectorized environments to initialize,
             by default None (which initializes all environments)
        options : dict
            Custom options for the initialization, content is the defined by each environment
        """
        if vec_mask is not None:
            # ggLog.info(f"self._ep_counter.device={self._ep_counter.device}, vec_mask.device={vec_mask.device}")
            masked_assign(self._ep_counter, vec_mask, self._ep_counter+1)
            masked_assign(self._ep_step_counter, vec_mask, 0)
            # th.where(vec_mask,self._ep_counter+1,self._ep_counter, out=self._ep_counter)
            # th.where(vec_mask,th.as_tensor(0, device=self._ep_step_counter.device),self._ep_step_counter, out=self._ep_step_counter)
            # self._ep_counter[vec_mask] += 1
            # self._ep_step_counter[vec_mask] = 0
        else:
            self._ep_counter += 1
            self._ep_step_counter.fill_(0)
        self._tot_init_counter += 1
        self._init_counter_since_reset += 1
        self._initialize_episodes(vec_mask, options)

    def get_ep_step_counter(self):
        return self._ep_step_counter

    @abstractmethod
    def _initialize_episodes(self, vec_mask : th.Tensor | None = None, options : dict = {}):
        """ Initialize the environments to an initial state. Called by initialize_episodes.
            Must be implemented in the environment definition.

        Parameters
        ----------
        vec_mask : th.Tensor | None, optional
            Boolean tensor of shape (num_envs,) indicating which vectorized environments to initialize,
             by default None (which initializes all environments)
        options : dict
            Custom options for the initialization, content is the defined by each environment
        """
        ...

    @abstractmethod
    def _build(self):
        """ Sets up the simulated/real scenario environment. Called only once at the construction of the environment.
        """
        ...

    
    def reset(self):
        """Re-initializes the scenario state to the initial state it had at build time and initializes. 
        """
        self._init_counter_since_reset = 0
        self._vstep_counter_since_reset = 0

    @abstractmethod
    def get_states(self) -> dict[str, th.Tensor]:
        ...

    @abstractmethod
    def get_observations(self, states : State) -> Observation:
        ...

    @abstractmethod
    def submit_actions(self, actions : th.Tensor):
        ...

    def post_step(self):
        """ Called after the actual stepping of the environment
        """
        pass

    def pre_step(self):
        """ Called before the actual stepping of the environment
        """
        pass

    def step(self):
        """ Steps the environment forward of one step. Custom environments hould not override this method, 
            override on_step() instead if needed (most of the times you shouldn't need to).
        """
        self.pre_step()
        th.add(self._ep_step_counter,1,out=self._ep_step_counter)
        self._tot_step_counter+=1
        self._th_tot_step_counter+=1
        self._vstep_counter_since_reset += 1
        self.post_step()

    @abstractmethod
    def get_times_since_build(self) -> th.Tensor:
        """ Environment time since episode start. Simulated time if it is a simulation.

        Returns
        -------
        th.Tensor
            Tensor of size (num_envs,) containing the time
        """
        ...

    @abstractmethod
    def get_times_since_ep_start(self) -> th.Tensor:
        """ Environment time since episode start. Simulated time if it is a simulation.

        Returns
        -------
        th.Tensor
            Tensor of size (num_envs,) containing the time in each simulation.
        """
        ...

    @abstractmethod
    def are_states_timedout(self, states : State) -> th.Tensor:
        """ Tells if the provided states represent environments that have timed out. 
            These are "truncated" episodes in OpenAI gym terminology

        Parameters
        ----------
        states : _type_
            Vectorized state in the format returned by get_states()

        Returns
        -------
        th.Tensor
            Boolean tensor of size (num_envs,)
        """
    

    @abstractmethod
    def are_states_terminal(self, states : State) -> th.Tensor:
        """ Tells if the provided states represent environments that have reached termination. 
            These are "terminated" episodes in OpenAI gym terminology

        Parameters
        ----------
        states : _type_
            Vectorized state in the format returned by get_states()

        Returns
        -------
        th.Tensor
            Boolean tensor of size (num_envs,)
        """
    
    @abstractmethod
    def compute_rewards(self, states : State, sub_rewards_return : dict | None = None) -> th.Tensor:
        """ Computes the rewards for the provided state.
            Can also return some extra information in extra_info_return

        Parameters
        ----------
        state : _type_
            _description_
        sub_rewards_return : dict | None, optional
            _description_, by default None

        Returns
        -------
        th.Tensor
            Tensor of shape (num_envs,num_rewards) containing the rewards for each state
        """
        ...

    @abstractmethod
    def get_ui_renderings(self, vec_mask : th.Tensor) -> tuple[list[th.Tensor], th.Tensor]:
        """Get environment renderings for user visualization.

        Parameters
        ----------
        vec_mask : th.Tensor
            Boolean tensor of shape (num_envs,) indicating which vectorized environments to render.

        Returns
        -------
        tuple[list[th.Tensor], th.Tensor]
            A tuple with a batch of batches of images in the first element and the sim time of each image
            in the second.
            The first element contains a list of length len(ui_cameras) containing tensors of shape
            (th.count_nonzero(vec_size), <image_shape>) and the second has shape(th.count_nonzero(vec_size), len(ui_cameras))
        """
        ...

    @abstractmethod
    def get_infos(self,state, labels : dict[str, th.Tensor] | None = None) -> dict[str, th.Tensor]:
        """ Gets environment specific extra information. The content is environment-defined, should not contain
            information actually used for the functioning of the environment, but just metrics or debug infos.

        Parameters
        ----------
        state : State
            States in the format used by get_states

        Returns
        -------
        dict[str, th.Tensor]
            _description_
        """
        ...

    def get_max_episode_steps(self) -> th.Tensor:
        """Gets the maximum episode duration for each single environment.

        Returns
        -------
        th.Tensor
            Tensor of size (num_envs,) and type th.long.
        """
        return self._max_ep_steps
    
    def get_max_possible_episode_steps(self) -> int:
        """Gets the maximum possible episode duration for each single environment, which is an upper bound of get_max_episode_steps().

        Returns
        -------
        int
            The maximum possible episode steps.
        """
        return self._max_possible_episode_steps
    

    def set_max_episode_steps(self, max_episode_steps : th.Tensor):
        """Gets the maximum episode duration for each single environment.

        Returns
        -------
        th.Tensor
            Tensor of size (num_envs,) and type th.long.
        """
        self._max_ep_steps = max_episode_steps

    @abstractmethod
    def close(self):
        """ Close the environment, releasing any resource that was held by it.
        """
        ...

    def set_seeds(self, seeds : th.Tensor):
        self._rng_seeds = seeds.expand((self.num_envs,))
        self._rng.manual_seed(th.sum(self._rng_seeds).item())


    def get_seeds(self):
        return self._rng_seeds

    
    def _thtens(self, data):
        return thtens(data, dtype=self._obs_dtype, device=self._th_device)

    def _thzeros(self, size : tuple[int,...], th_device : th.device | None = None, dtype : th.dtype | None = None):
        if th_device is None:
            th_device = self._th_device
        if dtype is None:
            dtype = self._obs_dtype
        return th.zeros(size, dtype=dtype).to(device=th_device, non_blocking=th_device.type=="cuda")
    
    def _thempty(self, size : tuple[int,...], th_device : th.device | None = None, dtype : th.dtype | None = None):
        if th_device is None:
            th_device = self._th_device
        if dtype is None:
            dtype = self._obs_dtype
        
        return th.empty(size, dtype=dtype).to(device=th_device, non_blocking=th_device.type=="cuda")
    
    def _thones(self, size : tuple[int,...], th_device : th.device | None = None, dtype : th.dtype | None = None):
        if th_device is None:
            th_device = self._th_device
        if dtype is None:
            dtype = self._obs_dtype
        return th.ones(size, dtype=dtype).to(device=th_device, non_blocking=th_device.type=="cuda")
    
    def _thfull(self, fill_value : float, size : tuple[int,...], th_device : th.device | None = None, dtype : th.dtype | None = None):
        if th_device is None:
            th_device = self._th_device
        if dtype is None:
            dtype = self._obs_dtype
        return th.full(fill_value=fill_value, size=size, dtype=dtype).to(device=th_device, non_blocking=th_device.type=="cuda")

    def _thrand(self, size : tuple[int,...]):
        if th.compiler.is_compiling():
            rng = None
        else:
            rng = self._rng
        return th.rand(size=size, dtype=self._obs_dtype, device=self._th_device, generator=rng)
    
    def _thrandn_clamp(self, size : tuple[int,...], min, max):
        if th.compiler.is_compiling():
            rng = None
        else:
            rng = self._rng
        return th.clamp(th.rand(size=size, dtype=self._obs_dtype, device=self._th_device, generator=rng), min=min, max=max)

    def _thrandn(self, size : tuple[int,...]):
        if th.compiler.is_compiling():
            rng = None
        else:
            rng = self._rng
        return th.randn(size=size, dtype=self._obs_dtype, device=self._th_device, generator=rng)
    
    def _thrandn_truncnorm(self, size : tuple[int,...], mean : float, std : float, min_val : float, max_val : float):
        if th.compiler.is_compiling():
            rng = None
        else:
            rng = self._rng
        # Inverse-cdf sampling. th.nn.init.trunc_normal_ uses rejection sampling, which syncs with the gpu to check
        # whether it is done.
        cdf_min = 0.5*(1.0 + math.erf((min_val-mean)/(std*math.sqrt(2.0))))
        cdf_max = 0.5*(1.0 + math.erf((max_val-mean)/(std*math.sqrt(2.0))))
        t = th.empty(size=size, dtype=self._obs_dtype, device=self._th_device)
        t.uniform_(2*cdf_min-1, 2*cdf_max-1, generator=rng)
        t.erfinv_()
        t.mul_(std*math.sqrt(2.0)).add_(mean)
        t.clamp_(min=min_val, max=max_val)
        return t