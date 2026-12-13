import time

import torch
import numpy as np


class Clock:
    """
    A class to measure inference time of a model running on a GPU.

    Note: Ensure that all models and input parameters are already on
    GPU, before passing to this class.
    """

    def __init__(self, itr_warmup=20, itr_average_time=1000, warmup_seconds=2.0):
        """
        itr_warmup       minimum number of untimed calls before measuring
        itr_average_time number of timed calls to average over
        warmup_seconds   minimum wall clock spent warming up

        Why the duration as well as the count: 20 iterations of these models is
        about 4 ms of work, which is enough to page in the kernels and let cuDNN
        settle on an algorithm, but nowhere near enough to bring the card out of
        its idle power state -- a GPU needs a few hundred ms of sustained load
        to ramp its clocks. Warming up for a fixed count alone therefore
        measures a partly idle card, and the result depends on how aggressively
        that particular card and driver manage power. Warming up for a fixed
        duration removes that dependence and makes the numbers comparable
        across hardware.
        """
        self.itr_warmup = itr_warmup
        self.itr_average_time = itr_average_time
        self.warmup_seconds = warmup_seconds
        self.starter = torch.cuda.Event(enable_timing=True)
        self.ender = torch.cuda.Event(enable_timing=True)
        self.device = 'cuda'

    def get_time(self, function, positional_arguments, n_items=1):
        """
        Times one call of `function` and returns the cost PER ITEM.

        n_items is the batch size. The papers quote inference time per profile,
        to be set against the cost of one radiative transfer simulation, so a
        batch of N must be divided by N. Leaving this at 1 while passing a
        batch silently reports the whole batch as if it were a single profile.

        Returns (avg_per_item_ms, std_per_item_ms).
        """

        print('\n \tMeasuring inference time (batch of %d). Please wait. \n' % n_items)
        
        time_keeping_array = np.zeros((self.itr_average_time, 1))

        # GPU WARM UP: at least itr_warmup calls, and at least warmup_seconds
        # of sustained load so the card reaches a stable clock state.
        warm_start = time.time()
        warm_iters = 0
        while (warm_iters < self.itr_warmup
               or time.time() - warm_start < self.warmup_seconds):
            _ = function(*positional_arguments)
            warm_iters += 1
        torch.cuda.synchronize()
        print('\t  warmed up: %d calls in %.1f s' % (warm_iters, time.time() - warm_start))
        print('\t  %s' % self._clock_state())

        # MEASURE PERFORMANCE
        with torch.no_grad():
            for i in range(self.itr_average_time):
                self.starter.record()
                _ = function(*positional_arguments)
                self.ender.record()
                
                # WAIT FOR GPU SYNCHRONIZATION
                torch.cuda.synchronize()
                curr_time = self.starter.elapsed_time(self.ender)
                time_keeping_array[i] = curr_time

        print('\t  %s' % self._clock_state())

        avg_time = np.sum(time_keeping_array) / self.itr_average_time
        std_time = np.std(time_keeping_array)

        # normalise to one profile
        return avg_time / float(n_items), std_time / float(n_items)

    @staticmethod
    def _clock_state():
        """
        Report the GPU's current clocks, so it is visible in the log whether the
        card actually ramped up. If it did not, the timing is of an idle GPU and
        is not comparable with a measurement taken on a card that did.
        """
        try:
            import subprocess
            out = subprocess.run(
                ['nvidia-smi', '--query-gpu=clocks.sm,clocks.max.sm,temperature.gpu,power.draw',
                 '--format=csv,noheader'],
                capture_output=True, text=True, timeout=5).stdout.strip().split('\n')[0]
            return 'sm clock / max / temp / power: %s' % out
        except Exception:
            return 'clock state unavailable'
