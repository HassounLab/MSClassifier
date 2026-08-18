from tqdm import tqdm
import threading
import time
import math

def time_tqdm(f, time_duration=5, **args):
    def show_progress_bar(duration, stop_event):
        num_tick_per_sec = 10

        num_iter = math.ceil(duration * num_tick_per_sec)
        curr_iter = 0
        start_time = time.time()
        with tqdm(total=num_iter, desc='Processing') as pbar:
            while curr_iter < num_iter:
                if stop_event.is_set():
                    break
                    
                curr_duration = time.time() - start_time
                curr_tick = int(num_tick_per_sec * curr_duration)
                delta_tick = curr_tick - curr_iter
                if delta_tick > 0:
                    pbar.update(delta_tick)
                    curr_iter += delta_tick
                    
                time.sleep(1/num_tick_per_sec)

            if curr_iter < num_iter:
                print('Nice: completed faster than expected')
                


        """
        duration = int(duration*10)
        for _ in tqdm(range(duration), desc="Processing"):
            if stop_event.is_set():
                break
            time.sleep(0.1)
        """

    # Start progress bar in a separate thread
    stop_event = threading.Event()
    progress_thread = threading.Thread(target=show_progress_bar, args=(time_duration, stop_event))
    progress_thread.start()

    # Run your actual function (blocking)
    res = f(**args)
    stop_event.set()

    # Wait for the progress bar thread to finish
    progress_thread.join()
    print('')

    return res
