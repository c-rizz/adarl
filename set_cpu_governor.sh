#!/bin/bash

echo "Current governor:"
grep . /sys/devices/system/cpu/cpu*/cpufreq/scaling_gov*

# Depending on its version and on the hardware, power-profiles-daemon may set only the firmware's power profile and
# not the governor, so the governor is always written as well.
if command -v powerprofilesctl > /dev/null; then
    echo "Setting power profile to performance"
    powerprofilesctl set performance || echo "Could not set the power profile, setting only the governor"
fi

echo "Setting CPU governor to performance"
echo performance | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

echo "New governor:"
grep . /sys/devices/system/cpu/cpu*/cpufreq/scaling_gov*
