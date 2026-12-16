#!/usr/bin/env python
"""
iSPEX IO file support functions
"""
import os
from classes import Ispeximage
import logging
import glob
import re

# adopt logger 
log = logging.getLogger('ispex-io')

def ispex_set_to_dict(source,
                      img_type='C',  # 'C' for card, 'S' for sky, 'W' for water
                      obs_type='observation', # 'fluorescent_lamp_cal', 'observation'
                      save_path_root='.',
                      calibration_root='cameras'):
    # find all images
    if not os.path.exists(source):
        log.error(f"File not found: {source}")
        raise FileNotFoundError(f"File path not found: {source}")

    image_paths = glob.glob(os.path.join(source, '*.DNG'))
    if len(image_paths) == 0:
        raise FileNotFoundError(f"No images found in {source}")

    # dictionary to organise the files
    ispex_set = {'E0': None, 'E1': None, 'E2': None, 'E3': None, 'E4': None}
    
    # Check that file spec conforms to expected pattern and populate the dictionary
    for impath in image_paths:
        log.info(f"Adding image to set: {impath}")
        pattern = re.compile(r"IMG_(?P<datestr>\d{8})_(?P<timestr>\d{4})_(?P<uuid>\w{4})_(?P<obstype>\w{1})_(?P<exposure_seq>\w{2}).DNG")
        match = pattern.match(os.path.basename(impath))
        if match is None:
            raise ValueError(f"Filename {os.path.basename(impath)} does not match expected pattern.")
        obstype = match.groupdict()['obstype']  # 'C', 'S', or 'W' for Card, Sky, Water
        if obstype != img_type:
            log.info(f"Skipping {obstype} image: {impath}")
            continue
        exposure = match.groupdict()['exposure_seq']  # E0, E1, E2, E3, or E4
        ispex_set[exposure] = Ispeximage(dng_path=impath,
                                         save_path_root=save_path_root,
                                         calibration_set=None,
                                         calibration_root=calibration_root,
                                         type=obs_type)

    return ispex_set
