import museval
import numpy as np


instruments = ['Violin', 'Viola', 'Cello', 'Bass', 
               'Flute', 'Clarinet', 'Oboe', 'Bassoon',
               'Horn', 'Trumpet', 'Trombone', 'Tuba',
               'Harp', 'Timpani', 'untunedpercussion']
               

experiments = ["exp/eval_baseline_input_concat/EvaluateResults_SynthSOD_test", "exp/eval_perm_input_concat/EvaluateResults_SynthSOD_test"]

for experiment in experiments:
    print(experiment)

    results = museval.EvalStore()
    results.load(experiment + "/results.pandas")
    results_agg = results.agg_frames_scores()

    songs = list(set([label[0] for label in list(results_agg.keys())]))

    ensemble_results = []
    orchestra_results = []

    for song in songs:
        song_result = [results_agg[song][instrument]['SDR'] for instrument in instruments]

        nb_instruments = np.isfinite(np.array([results_agg[song][instrument]['SDR'] for instrument in instruments])).sum()
        if nb_instruments <= 5:
            ensemble_results.append(song_result)
        else:
            orchestra_results.append(song_result)
    
    ensemble_results = np.array(ensemble_results)
    orchestra_results = np.array(orchestra_results)

    ensemble_results_agg = np.nanmedian(ensemble_results, axis=0)
    orchestra_results_agg = np.nanmedian(orchestra_results, axis=0)

    print("Ensemble results:")
    print("Instrument | Separated SDR")
    
    for instrument, result in zip(instruments, ensemble_results_agg):
        print(f"{instrument:20s} | {result:.4f}")

    print("\n")

    print("Orchestra results:")
    print("Instrument | Separated SDR")
    for instrument, result in zip(instruments, orchestra_results_agg):
        print(f"{instrument:20s} | {result:.4f}")

    print("\n------\n")
