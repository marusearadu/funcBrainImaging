import mne
import numpy as np
import matplotlib.pyplot as plt
import os

subject = 1
os.chdir(f"/path/to/mri/subject{subject}/bem/") # SET THIS APPROPRIATELY

# Check visually the BEM surfaces
# mne.viz.plot_bem(subject=f'S{subject}', brain_surfaces='white')

#%% NO NEED TO RUN THESE LINES FOR LAST PART OF THE MEG ANALYSIS
# Create a single-compartment BEM model
model_surfaces = mne.make_bem_model(subject=f'S{subject}', conductivity=[0.3])
bem = mne.make_bem_solution(model_surfaces)
# Establish the source space
src = mne.setup_source_space(subject=f'S{subject}', spacing='oct6', add_dist=False)

#%% SAME HERE

#Establish the coordinate transformation between MEG and MRI
# See https://www.slideshare.net/mne-python/mnepython-coregistration
# and save a “…/meg/S2/S2-trans.fif” file
mne.gui.coregistration(subject=f'S{subject}')


#%% RUN INITIAL CELL & EVERYTHING FROM HERE
rawFile = f"/path/to/cleaned.fif" # SET THIS APPROPRIATELY
raw = mne.io.read_raw_fif(rawFile, preload = True)

#%%
fwdname = f"/path/to/forward_solution.fif" # SET THIS APPROPRIATELY
# mne.write_forward_solution(fwdname, fwd)
fwd = mne.read_forward_solution(fwdname)

#%%
fwd = mne.convert_forward_solution(fwd, surf_ori = True)
fwd = mne.pick_types_forward(fwd, meg = True, eeg = False)

#%%
import pandas as pd

logs = pd.read_csv(f"/path/to/meg.logs",
                   sep = "\t", skiprows = 2, skip_blank_lines = True).drop(['Subject'], axis = 1)
logs = logs[(logs.Code != 'rest') & (~pd.isna(logs.Code))].reset_index(drop = True)
oneBack = np.where(logs.Code[:-1].reset_index(drop = True) == logs.Code[1:].reset_index(drop = True))[0] + 1
justForShow = np.concatenate([oneBack, oneBack - 1])
justForShow.sort()

projector_delay = 0.010 # For the new (2019-09 onwards) Aalto setup 
events = mne.find_events(raw, min_duration = 0.005, mask=255)
events = mne.event.shift_time_events(events, [1, 2, 3, 4],
                                     projector_delay, raw.info['sfreq'])
event_id_all = dict(random = 1, modified = 2, original = 3, objects = 4)
assert events.shape[0] == logs.shape[0], 'Unequal number of events found!'

eventsWithoutOneBack = np.delete(events, oneBack, axis = 0)

#%%
tmin, tmax = -0.5, 1.0

epochs = mne.Epochs(raw, eventsWithoutOneBack, event_id = event_id_all,
                    tmin = tmin, tmax = tmax,
                    baseline = (-0.5, -0.05),
                    preload = True, reject = dict(grad = 4000e-13),
                    decim = 2)

noise_cov = mne.compute_covariance(epochs, tmax = 0)
evokeds = {cat: epochs[cat].average() for cat in event_id_all}
mne.viz.evoked.plot_evoked_topo(
    [evokeds['modified'], evokeds['original'], evokeds['random'], evokeds['objects']], 
    scalings = dict(grad=3e13, mag=5e14), background_color = 'k', 
    title = f'Averaged evoked responses for subject {subject}',
    color = ['#00FFFF', '#FF00FF', '#FFFF00', '#FFA500']
)
#%%
'''
plt.style.use('dark_background')
plt.rcParams['grid.color'] = (0.5, 0.5, 0.5, 1)
plt.rcParams['font.size']  = 18
plt.figure(figsize = (13.5, 9))
combinations = np.array(list(zip(['modified', 'original', 'random', 'objects'], ['#00FFFF', '#FF00FF', '#FFFF00', '#FFA500'])))
for (cat, color) in combinations:
    avgd = evokeds[cat].data.mean(axis = 0)
    plt.plot(np.arange(-0.5, 1.001, 0.004)[75:326], avgd[75:326], label = cat, color = color, linewidth = 1.5)

plt.xlabel('Time (ms)')
plt.ylabel('Source amplitude (Tesla * 10^(-13))')
plt.ylim(-4.5e-13, 4.5e-13)
plt.yticks(np.arange(-4e-13, 4.5e-13, 1e-13), labels = np.arange(-4, 4.5, 1))
plt.xlim(-0.25, 0.85)
plt.xticks(np.arange(-0.2, 0.81, 0.1), labels = np.arange(-200, 810, 100).astype(int))
plt.grid()
plt.axhline(0, color='white', linewidth = 0.4)

plt.axvline(0, color='white', linewidth = .7, linestyle = (0, (10, 10)))
plt.axvline(0.5, color='white', linewidth = .7, linestyle = (0, (10, 10)))

plt.title(f"Averaged responses per category for subject {subject}", fontsize = 20)
plt.legend()
plt.axhline(0)
plt.axvline(0)
plt.axvline(0.5)
plt.savefig(f'/u/09/sclearm1/unix/Desktop/wholeBrainAveragesS{subject}.pdf')
plt.show()

annotation = mne.read_labels_from_annot(f'S{subject}', parc = 'aparc.a2009s')
snr = 3
lambda2 = 1.0 / snr ** 2
inv = mne.minimum_norm.make_inverse_operator(evokeds['modified'].info, fwd, noise_cov, loose = 0.2, depth = 0.8)
source_estimate = mne.minimum_norm.apply_inverse(evokeds['modified'], inv, lambda2, pick_ori = None)
brain = source_estimate.plot(surface = 'inflated', hemi = 'rh')
labelColorings = [("G_and_S_occipital_inf-rh", "#008080"), 
                 ("G_oc-temp_lat-fusifor-rh",  "#FF7F50"),
                 ("S_temporal_sup-rh",         "#9467BD"),
                 ("G_temporal_middle-rh",      "#2ECC71"),
                 ("Pole_temporal-rh",          "#6A5ACD"),
                 ("G_oc-temp_med-Parahip-rh",  "#DC143C")]
for roiname, color in labelColorings:
    roilabel = [label for label in annotation if label.name == roiname][0]
    brain.add_label(roilabel, alpha = 0.9, color = color)
'''
annotation = mne.read_labels_from_annot(f'S{subject}', parc = 'aparc.a2009s')
snr = 3
lambda2 = 1.0 / snr ** 2
cat = 'original'
inv = mne.minimum_norm.make_inverse_operator(evokeds[cat].info, fwd, noise_cov, loose = 0.2, depth = 0.8)
source_estimate = mne.minimum_norm.apply_inverse(evokeds[cat], inv, lambda2, pick_ori = None)
brain = source_estimate.plot(surface = 'inflated', hemi = 'both')
#%%
timecourse = dict()
annotation = mne.read_labels_from_annot(f'S{subject}', parc = 'aparc.a2009s')
snr = 3
lambda2 = 1.0 / snr ** 2
for cat in ['modified', 'objects', 'random', 'original']:
    inv = mne.minimum_norm.make_inverse_operator(evokeds[cat].info, fwd, noise_cov, loose = 0.2, depth = 0.8)
    source_estimate = mne.minimum_norm.apply_inverse(evokeds[cat], inv, lambda2, pick_ori = None)
    brain = source_estimate.plot(surface = 'inflated', hemi = 'both')
    # brain.show_view('lateral')
    
    regions = {}
    for roilabel in annotation:
        brain.remove_labels()
        brain.add_label(roilabel, alpha = 0.6, color = 'green')
        regions[roilabel.name] = source_estimate.extract_label_time_course(roilabel, inv['src'])
        
    timecourse[cat] = regions
    print(f"Category {cat} done.")

inv = mne.minimum_norm.make_inverse_operator(evokeds[cat].info, fwd, noise_cov, loose = 0.2, depth = 0.8)
source_estimate = mne.minimum_norm.apply_inverse(evokeds[cat], inv, lambda2, pick_ori = None)
brain = source_estimate.plot(surface = 'inflated', hemi = 'rh')
regions = [("G_and_S_occipital_inf-rh", "OFA (RH)"), 
          ("G_oc-temp_lat-fusifor-rh",  "FFA (RH)"),
          ("S_temporal_sup-rh",        "pSTS (RH)"),
          ("G_temporal_middle-rh",     "aMTG (RH)"),
          ("Pole_temporal/-rh",           "TP (RH)"),
          ("G_oc-temp_med-Parahip-rh", "Parahippocampal (RH)")]
for region, _ in regions:
    brain.add_label(region, alpha = 0.6, color = 'green')
#%%
plt.style.use('dark_background')
plt.rcParams['grid.color'] = (0.5, 0.5, 0.5, 1)
plt.rcParams['font.size']  = 18
# original colormap:
# combinations = np.array([
#     ('modified', '#0080FF'), 
#     ('original', '#FF007F'), 
#     ('random', '#FF8000'), 
#     ('objects', '#00CC66')
#    ])
combinations = np.array(list(zip(['modified', 'original', 'random', 'objects'], ['#00FFFF', '#FF00FF', '#FFFF00', '#FFA500'])))
def plot(reg: str, alias: str, minY: float, maxY: float, gapY: float, conditionsWithColors):
    plt.figure(figsize = (13.5, 9))
    extens = ""
    for cat, color in conditionsWithColors: # 
        plt.plot(source_estimate.times[75:326], timecourse[cat][reg.name].T[75:326], label = cat, color = color, linewidth = 1.5)
        extens += cat[0].upper()
    plt.xlabel('Time (ms)')
    plt.ylabel('Activation z-score')
    plt.ylim(minY, maxY)
    plt.yticks(np.arange(minY, maxY + 0.001, gapY))
    plt.xlim(-0.25, 0.85)
    plt.xticks(np.arange(-0.2, 0.81, 0.1), labels = np.arange(-200, 810, 100).astype(int))
    plt.grid()
    plt.axhline(0, color='white', linewidth = 0.4)
    
    textGap = (maxY - minY) * 0.015
    plt.axvline(0, color='white', linewidth = .7, linestyle = (0, (10, 10)))
    plt.text(0, maxY - textGap, 'stimulus onset', color='white', rotation=90, 
             verticalalignment='top', horizontalalignment='right')
    plt.axvline(0.5, color='white', linewidth = .7, linestyle = (0, (10, 10)))
    plt.text(0.5, maxY - textGap, 'stimulus offset', color='white', rotation=90, 
             verticalalignment='top', horizontalalignment='right')
    
    plt.title(f"Activity for subject {subject} within the {alias}", fontsize = 20)
    plt.legend()
    plt.savefig(f'/u/09/sclearm1/unix/Desktop/figures/S{subject}-{alias}-{extens}.png')
    plt.show()

regions = [("G_and_S_occipital_inf-rh", "OFA (RH)"), 
          ("G_oc-temp_lat-fusifor-rh",  "FFA (RH)"),
          ("S_temporal_sup-rh",        "pSTS (RH)"),
          ("G_temporal_middle-rh",     "aMTG (RH)"),
          ("Pole_temporal-rh",           "TP (RH)"),
          ("G_oc-temp_med-Parahip-rh", "Parahippocampal (RH)")]
plotParams1 = [(-0.4, 2.4, 0.4), # minY, maxY, gapY
               (-0.4, 4.0, 0.4),
               (-0.4, 0.8, 0.2),
               (-0.4, 0.8, 0.2),
               (-0.4, 1.0, 0.2),
               (-0.4, 6.4, 0.4)]
plotParams2 = [(-0.4, 9.2, 0.8),
               (-0.4, 8.4, 0.8),
               (-0.6, 0.6, 0.2),
               (-0.6, 0.6, 0.2),
               (-1.2, 0.6, 0.2),
               (-0.4, 8.4, 0.8)]
if subject == 1:
    plotParams = plotParams1
else:
    plotParams = plotParams2
for ((name, alias), (minimum, maximum, gap)) in zip(regions, plotParams):    
    roilabel = [label for label in annotation if label.name == name][0]
    plot(roilabel, alias, minimum, maximum, gap, combinations[[3, 2, 1, 0]])
