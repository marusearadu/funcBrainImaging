import numpy as np
import pandas as pd
import mne
mne.set_log_level('ERROR')

import os
from pathlib import Path 

import gc
gc.enable()
# %matplotlib qt

try:
    mridir = os.environ['SUBJECTS_DIR']
except KeyError:
    print('SUBJECTS_DIR not set. You probably have not run the setup script')
    mridir = "/path/to/mri/dir"  # CHANGE TO THE APPROPRIATE PATH
    print('Assuming: ' + mridir)
    os.environ['SUBJECTS_DIR'] = mridir

subject = 1
megdir        = Path(os.path.split(mridir)[0] + '/meg/')
saveCleanedTo = megdir / Path(f"S{subject}")
rawFile       = saveCleanedTo / Path(f'G8S{subject}_raw_mc.fif')
assert saveCleanedTo.exists()

raw = mne.io.read_raw_fif(rawFile, preload = True)
raw.filter(l_freq = 1.0, h_freq = 40.0)
raw.plot()


#%% Preparations
mne.set_log_level('INFO')

eog_evoked = mne.preprocessing.create_eog_epochs(raw).average()
eog_evoked.apply_baseline(baseline = (None, -0.2))
eog_evoked.plot_joint()

ecg_evoked = mne.preprocessing.create_ecg_epochs(raw).average()
ecg_evoked.apply_baseline(baseline = (None, -0.2))
ecg_evoked.plot_joint()

#%% Fit ICA

icaPath = saveCleanedTo / Path(f'solutionS{subject}-ica.fif')
if icaPath.exists():
    ica = mne.preprocessing.read_ica(icaPath)
else:
    ica = mne.preprocessing.ICA(n_components = 30, max_iter = "auto", method = "picard")
    ica.fit(raw)

ica.plot_components()
ica.plot_sources(raw)
print(ica.exclude)
#%% ADD THE COMPONENTS TO BE EXCLUDED HERE
ica.exclude = []

#%% Save cleaned data
cleaned = ica.apply(raw.copy())
cleanedPath = saveCleanedTo / Path("_cleaned.".join(rawFile.name.split('.')))
if not cleanedPath.exists():
    cleaned.save(cleanedPath)
    print(f"Saved cleaned file to {cleanedPath}")
else:
    print(f"Cleaned file {cleanedPath} already exists!")

if not icaPath.exists():
    ica.save(icaPath)
    print(f"Saved ICA solution to {icaPath}")
else:
    print(f"ICA solution already exists at {icaPath}!")    

del raw, ica
cleaned.plot()


# Visualize the average response on a single channel
# ch_names = epochs.info['ch_names']
# pick_one = mne.pick_channels(ch_names = ch_names, include = ["MEG 2341"])
# ave['Vis_R_Low'].plot(picks = pick_one, window_title = title)

#%% Removing the 1-back task + plotting

logs = pd.read_csv(megdir / Path(f"S{subject}/0{subject}-meg_experiment.log"), sep = "\t", skiprows = 2, skip_blank_lines = True).drop(['Subject'], axis = 1)
logs = logs[(logs.Code != 'rest') & (~pd.isna(logs.Code))].reset_index(drop = True)
oneBack = np.where(logs.Code[:-1].reset_index(drop = True) == logs.Code[1:].reset_index(drop = True))[0] + 1
justForShow = np.concatenate([oneBack, oneBack - 1])
justForShow.sort()
logs.iloc[justForShow]

#%%
projector_delay = 0.010 # For the new (2019-09 onwards) Aalto setup 
events = mne.find_events(cleaned, min_duration = 0.005, mask=255)
events = mne.event.shift_time_events(events, [1, 2, 3, 4],
                                     projector_delay, cleaned.info['sfreq'])
event_id_all = dict(random = 1, modified = 2, original = 3, objetcs = 4)
assert events.shape[0] == logs.shape[0], 'Unequal number of events found!'

eventsWithoutOneBack = np.delete(events, oneBack, axis = 0)
eventsWithoutOneBack.shape

#%%

tmin, tmax = -0.5, 1.0

epochs = mne.Epochs(cleaned, eventsWithoutOneBack, event_id = event_id_all,
                    tmin = tmin, tmax = tmax,
                    baseline = (-0.2, -0.05),
                    preload = True, reject = dict(grad = 4000e-13),
                    decim = 2)
epochs.plot()
epochs

#%%
evokeds = {cat: epochs[cat].average() for cat in event_id_all}

mne.viz.evoked.plot_evoked_topo([evokeds['modified'], evokeds['original']],
                                scalings = dict(grad=3e13, mag=5e14))

freqs = np.linspace(2.0, 40.0, num = 30)
n_cycles = freqs / 2.0  # different number of cycles per frequency
power = mne.time_frequency.tfr_morlet(epochs['modified'], freqs = freqs, n_cycles = n_cycles,
                                      use_fft = True, return_itc = False, decim = 2, n_jobs = 4)
power.plot_topo(baseline = (-0.4, -0.1), mode = 'logratio')