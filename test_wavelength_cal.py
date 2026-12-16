#!/usr/bin/env python
"""
Process iSPEX calibration images of fluorescent lamp
Only using the 'C' (card) observations, but looking at each Exposure
"""

from ispex_io import ispex_set_to_dict
import logging

# set up logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

log = logging.getLogger('ispex')

cal_set = ispex_set_to_dict(source='cameras/iPhone14_4/iSPEX_Set_20250813_1501_59E5',
                       img_type='C',
                       obs_type='fluorescent_lamp_cal',
                       save_path_root='test_outputs',
                       calibration_root='cameras')

# Process each image in the calibration set
for exposure in cal_set:
    if cal_set[exposure] is None:
        log.warning(f"Missing image for exposure {exposure}")
    else:
        log.info(f"Processing exposure {exposure}")
        cal_set[exposure].process()
        cal_set[exposure].plot_bounding_areas()
        # self.plot_background_correction()
        # self.plot_spectra()
        # self.plot_fluorescent_lines()

