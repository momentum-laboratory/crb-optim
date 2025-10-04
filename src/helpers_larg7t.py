import os
import numpy as np

from cest_mrf.dictionary.generation import generate_mrf_cest_dictionary
from cest_mrf.write_scenario import write_yaml_dict

from sequence import write_preclinical_sequence

# dictionary generation function with sequence definitions
def generate_dict(cfg, output_f, if_write_seq=True, equals=None):
    # Define output filenames
    yaml_fn = cfg['yaml_fn']
    seq_fn = cfg['seq_fn']
    dict_fn = cfg['dict_fn']

    if output_f is not None:
        yaml_fn = os.path.join(output_f, yaml_fn)
        seq_fn = os.path.join(output_f, seq_fn)
        dict_fn = os.path.join(output_f, dict_fn)

    # Write the yaml-file
    write_yaml_dict(cfg, yaml_fn)
    
    if  if_write_seq:
        # Write the seq file for a 2d experiment
        # for more info about the seq file, check out the pulseq-cest repository
        seq_defs = {}
        seq_defs['n_pulses'] = [1]*len(cfg['B1pa'])  # number of pulses
        seq_defs['tp'] = 3   # pulse duration [s]
        seq_defs['td'] = 0   # interpulse delay [s]
        seq_defs['trec'] = [1]*len(cfg['B1pa'])   # delay before readout [s]
        seq_defs['DCsat'] = seq_defs['tp']/(seq_defs['tp']+seq_defs['td']) # duty cycle
        seq_defs['offsets_ppm'] = [3.0]*len(cfg['B1pa'])  # offset vector [ppm]
        seq_defs['num_meas'] = len(seq_defs['offsets_ppm'])          # number of repetition
        seq_defs['Tsat'] = np.array(seq_defs['n_pulses'])*(seq_defs['tp']+ seq_defs['td'])-seq_defs['td']
        seq_defs['b0'] = cfg['b0']        # B0 [T]
        seq_defs['b1pa'] = cfg['b1pa']    # B1 peak amplitude [uT]

        seqid = os.path.splitext(seq_fn)[1][1:]
        seq_defs['seq_id_string'] = seqid  # unique seq id

        write_preclinical_sequence(seq_defs, seq_fn)
        
    return generate_mrf_cest_dictionary(seq_fn=seq_fn, param_fn=yaml_fn, dict_fn=dict_fn, num_workers=cfg['num_workers'], axes='xy', equals=equals, shuffle=True)