import os
import yaml

import numpy as np
import pypulseq as pp

from cest_mrf.write_scenario import write_yaml_dict
from cest_mrf.write_scenario import write_yaml_dict
from cest_mrf.dictionary.generation import generate_mrf_cest_dictionary
from sequence import write_clinical_sequence


def generate_dict_from_seq(cfg, output_f, equals=None):

    # Define output filenames
    yaml_fn = cfg['yaml_fn']
    seq_fn = cfg['seq_fn']
    dict_fn = cfg['dict_fn']

    if output_f is not None:
        yaml_fn = os.path.join(output_f, yaml_fn)
        # seq_fn = os.path.join(output_f, seq_fn)
        dict_fn = os.path.join(output_f, dict_fn)

    # Write the yaml-file
    write_yaml_dict(cfg, yaml_fn)

    dictionary = generate_mrf_cest_dictionary(seq_fn=seq_fn, param_fn=yaml_fn, dict_fn=dict_fn, shuffle=cfg['shuffle'], num_workers=cfg['num_workers'], axes='xy', equals=equals)
    return dictionary


def generate_dict(cfg, defs=None, output_f=None, if_write_seq=True, equals=None):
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
    
    if defs is not None and if_write_seq:
        # Write the seq file for a 2d experiment
        # for more info about the seq file, check out the pulseq-cest repository
        seq_defs = {}
        seq_defs["n_pulses"] = [13]*defs['num_meas']  # number of pulses
        seq_defs["num_meas"] = defs['num_meas'] # number of repetition
        seq_defs["tp"] = defs['tp'] # pulse duration [s]
        seq_defs["td"] = defs['td']  # interpulse delay [s]
        seq_defs["offsets_ppm"] = defs['offsets_ppm']  # offset frequencies [ppm]



        seq_defs["dcsat"] = (seq_defs["tp"]) / (seq_defs["tp"] + seq_defs["td"])  # duty cycle
        seq_defs["tsat"] = defs['tsat']  # saturation time [s]
        seq_defs["trec"] = defs['trec'] # net recovery time [s]
        seq_defs["spoiling"] = True

        seqid = os.path.splitext(seq_fn)[1][1:]
        seq_defs['seq_id_string'] = seqid  # unique seq id

        # we vary B1 for the dictionary generation
        seq_defs['b1pa'] = defs['b1pa']
        seq_defs["b1rms"] = seq_defs["b1pa"]

        lims = pp.Opts(
            max_grad=40,
            grad_unit="mT/m",
            max_slew=130,
            slew_unit="T/m/s",
            rf_ringdown_time=30e-6,
            rf_dead_time=100e-6,
            rf_raster_time=1e-6,
            gamma=cfg['gamma']/2/np.pi*1e6,
        )

        seq_defs["gamma_hz"] = lims.gamma * 1e-6
        seq_defs["freq"] = cfg['freq']
        seq_defs['b0'] = seq_defs['freq'] / seq_defs["gamma_hz"]

        write_clinical_sequence(seq_defs, seq_fn, lims, type_s='simulation')
        

    return generate_mrf_cest_dictionary(seq_fn=seq_fn, param_fn=yaml_fn, dict_fn=dict_fn, num_workers=cfg['num_workers'], axes='xy', equals=equals, shuffle=cfg['shuffle'])


def generate_dict_b0b1(cfg, defs, output_f, equals=None):
    dicts = []
    if_write_seq = True
    # Check if 'rel_b1' is in cfg and it is a list
    if isinstance(cfg.get('rel_b1'), list):
        rel_b1 = cfg['rel_b1']
    elif isinstance(cfg.get('rel_b1'), float):
        rel_b1 = [cfg['rel_b1']]
    else:
        rel_b1 = [None]  # Use a list with None to iterate once if 'rel_b1' is not provided

    # Check if 'b0_inhom' is in cfg and it is a list
    if isinstance(cfg.get('b0_inhom'), list):
        b0_inhom = cfg['b0_inhom']
    elif isinstance(cfg.get('b0_inhom'), float):
        b0_inhom = [cfg['b0_inhom']]
    else:
        b0_inhom = [None]  # Use a list with None to iterate once if 'b0_inhom' is not provided
    
    for b0 in b0_inhom:
        for r_b1 in rel_b1:
            cfg_modified = cfg.copy()
            cfg_modified['dict_fn'] = cfg['dict_fn'].replace('.mat', f'_b0_{b0}_r_b1_{r_b1}.mat')
            cfg_modified['yaml_fn'] = cfg['yaml_fn'].replace('.yaml', f'_b0_{b0}_r_b1_{r_b1}.yaml')
            
            if b0 is not None:
                cfg_modified['b0_inhom'] = b0
            if r_b1 is not None:
                cfg_modified['rel_b1'] = r_b1
            
            dictionary = generate_dict(cfg_modified, defs, output_f, if_write_seq, equals=equals)
            if_write_seq = False

            if 't1w' in dictionary:
                if r_b1 is not None:
                    dictionary['rel_b1'] = [r_b1] * len(dictionary['t1w'])
                if b0 is not None:
                    dictionary['b0_inhom'] = [b0] * len(dictionary['t1w'])
                dicts.append(dictionary)
                

    # Merge list of dictionaries into a single dictionary
    if dicts:
        combined_dict = {}
        for key in dicts[0].keys():
            combined_dict[key] = np.concatenate([d[key] for d in dicts])
    else:
        combined_dict = generate_dict(cfg_modified, defs, output_f, equals=equals)
    
    return combined_dict


def generate_dict_t2star(cfg, defs, output_f, equals=None):
    dicts = []
    if_write_seq = True
    # Check if 'rel_b1' is in cfg and it is a list
    if isinstance(cfg.get('t2star'), list):
        t2star = cfg['t2star']
    elif isinstance(cfg.get('t2star'), float):
        t2star = [cfg['t2star']]
    else:
        t2star = [None]  # Use a list with None to iterate once if 'rel_b1' is not provided
    
    for t2s in t2star:
        cfg_modified = cfg.copy()
        cfg_modified['dict_fn'] = cfg['dict_fn'].replace('.mat', f'_t2s_{t2s}.mat')
        cfg_modified['yaml_fn'] = cfg['yaml_fn'].replace('.yaml', f'_t2s_{t2s}.yaml')
        
        if t2s is not None and t2s > 0:
            cfg_modified['t2star'] = t2s
        elif t2s == 0: # 0 stands for no t2star simulation
            cfg_modified['isochromats'] = 0
        
        dictionary = generate_dict(cfg_modified, defs, output_f, if_write_seq, equals=equals)
        if_write_seq = False

        if 't1w' in dictionary:
            if t2s is not None:
                dictionary['t2star'] = [t2s] * len(dictionary['t1w'])
            dicts.append(dictionary)
        
    # Merge list of dictionaries into a single dictionary
    if dicts:
        combined_dict = {}
        for key in dicts[0].keys():
            combined_dict[key] = np.concatenate([d[key] for d in dicts])
    else:
        combined_dict = generate_dict(cfg_modified, defs, output_f, equals=equals)
    
    return combined_dict


def generate_dict_t2dash(cfg, defs, output_f, equals=None):
    dicts = []
    if_write_seq = True
    # Check if 'rel_b1' is in cfg and it is a list
    if isinstance(cfg.get('t2dash'), list):
        t2dash = cfg['t2dash']
    elif isinstance(cfg.get('t2dash'), float):
        t2dash = [cfg['t2dash']]
    else:
        t2dash = [None]  # Use a list with None to iterate once if 'rel_b1' is not provided
    
    for t2d in t2dash:
        cfg_modified = cfg.copy()
        cfg_modified['dict_fn'] = cfg['dict_fn'].replace('.mat', f'_t2d_{t2d}.mat')
        cfg_modified['yaml_fn'] = cfg['yaml_fn'].replace('.yaml', f'_t2d_{t2d}.yaml')
        
        if t2d is not None and t2d > 0:
            cfg_modified['t2dash'] = t2d
        elif t2d == 0: # 0 stands for no t2dtar simulation
            cfg_modified['isochromats'] = 0
        
        dictionary = generate_dict(cfg_modified, defs, output_f, if_write_seq, equals=equals)
        if_write_seq = False

        if 't1w' in dictionary:
            if t2d is not None:
                dictionary['t2dash'] = [t2d] * len(dictionary['t1w'])
            dicts.append(dictionary)
        
    # Merge list of dictionaries into a single dictionary
    if dicts:
        combined_dict = {}
        for key in dicts[0].keys():
            combined_dict[key] = np.concatenate([d[key] for d in dicts])
    else:
        combined_dict = generate_dict(cfg_modified, defs, output_f, equals=equals)
    
    return combined_dict