#!/usr/bin/env python
"""
Process iSPEX calibration images of Water, Sky and Card 
Including multiple exposures
"""
import os
from ispex_io import ispex_set_to_dict
import logging

logging.basicConfig(level=logging.INFO)
log = logging.getLogger('ispex')

# where are the images stored
img_path = os.path.abspath("example_inputs/iSPEX_Set_20250806_0925_3537")
save_path = os.path.abspath(os.path.join("example_outputs", os.path.basename(img_path)))

if not os.path.isdir(save_path):
    os.makedirs(save_path)

card_set = ispex_set_to_dict(source=img_path,
                       img_type='C',
                       obs_type='observation',
                       save_path_root=save_path,
                       calibration_root='cameras')
water_set = ispex_set_to_dict(source=img_path,
                       img_type='W',
                       obs_type='observation',
                       save_path_root=save_path ,
                       calibration_root='cameras')
sky_set = ispex_set_to_dict(source=img_path,
                       img_type='S',
                       obs_type='observation',
                       save_path_root=save_path,
                       calibration_root='cameras')

# Process each set
for set in [card_set, water_set, sky_set]:
    for exposure in set:
        if set[exposure] is None:
            log.warning(f"Missing image for exposure {exposure}")
        else:
            try:
                log.info(f"Processing {exposure}")
                set[exposure].process()
                set[exposure].plot_bounding_areas()
                #set[exposure].plot_background_correction()
                set[exposure].plot_spectra()
            except Exception as e:
                log.error(f"Error processing {set[exposure].dng_path}: {e}")
                continue

# quality control - which image exposures should be used for Rrs
# Produce Rrs (using new class in classes.py)
