from tqdm import tqdm
import numpy as np

import jax
import jax.numpy as jnp

from functools import partial

@jax.jit
def matrix_multiply(nb_data_slice, norm_dict):
    return nb_data_slice @ norm_dict

@jax.jit
def compute_constraint(c_score, dict_values, map_values, step):
    # Use broadcasting to compute the constraint
    constraint = jnp.abs(dict_values - map_values) < step
    return c_score*constraint[:, :, 0].T

# @partial(jax.jit, donate_argnames=('dps', 'dps_indexes'))
# @jax.jit jit doesn't work naively
def matrices_multiply(nb_data_slice, norm_dict, r_dicts, maps, steps, slice_idx, dps, dps_indexes, temp):
    for j in range(nb_data_slice.shape[0]):

        if np.linalg.norm(nb_data_slice[j, ...].flatten()) < 1e-8:
            continue
        c_score = matrix_multiply(nb_data_slice[j, ...], norm_dict)
        if r_dicts is not None:
            for i in range(r_dicts.shape[0]):
                c_score = compute_constraint(c_score, r_dicts[i], maps[i][j, ..., slice_idx], steps[i])

        idx_range = slice(j*nb_data_slice.shape[1], (j+1)*nb_data_slice.shape[1])

        dps_indexes = dps_indexes.at[idx_range, slice_idx].set(jnp.argmax(c_score, axis=1))
        dps = dps.at[idx_range, slice_idx].set(c_score[temp, dps_indexes[idx_range, slice_idx]])


    return dps, dps_indexes


from jax import make_jaxpr

def _dp_process_np(n_data_batched, norm_dict, slices_to_process, n2d_pixels, n_slices, restrict):
    dps = jnp.zeros((n2d_pixels, n_slices), dtype=np.float32)
    dps_indexes = jnp.zeros((n2d_pixels, n_slices), dtype=int)

    temp = np.arange(n_data_batched.shape[1])

    if restrict is not None:
        r_dicts = [v['dict'] for k, v in restrict.items()]
        maps = [v['map'] for k, v in restrict.items()]
        steps = [v['step'] for k, v in restrict.items()]

        r_dicts = jnp.stack(r_dicts, axis=0)
        maps = jnp.stack(maps, axis=0)
        steps = jnp.stack(steps, axis=0)
    else:
        r_dicts, maps, steps = None, None, None

    
    for i in tqdm(slices_to_process, desc="Processing slices"):

        dps, dps_indexes = matrices_multiply(n_data_batched[..., i], norm_dict, r_dicts, maps, steps, i, dps, dps_indexes, temp)

    return dps, dps_indexes
    
def dp_process(dictionary, data, cfg=None, n_slice='all', batch_size=256, restrict=None, M0_data=None, M0_dict=None, norm_type=None, do_norm=True):
    quant_maps = {}
    if n_slice == 'all':
        slices_to_process = np.arange(data.shape[-1])
    else:
        slices_to_process = [n_slice]

    n_iter, r_raw_data, c_raw_data, n_slices = data.shape
    data_flat = data.reshape((n_iter, r_raw_data * c_raw_data, n_slices), order='F')

    if M0_data is not None and M0_dict is not None:
        norm_dict = dictionary['sig'].T / (M0_dict + 1e-8)
        norm_data = data_flat / (M0_data.reshape((1, r_raw_data * c_raw_data, n_slices), order='F') + 1e-8)
        
        norm_dict[norm_dict>1] = 1
        norm_data[norm_data>1] = 1
    elif do_norm:
        norm_dict = dictionary['sig'].T/ (np.linalg.norm(dictionary['sig'].T, axis=0, keepdims=True, ord=norm_type) + 1e-8)
        norm_data = data_flat / (np.linalg.norm(data_flat, axis=0, keepdims=True, ord=norm_type) + 1e-8)
    else:
        norm_dict = dictionary['sig'].T
        norm_data = data_flat

    norm_dict = norm_dict.astype(np.float32)

    if restrict is not None:
        # constraint_masks = {}
        for k, v in restrict.items():
            restrict[k]['map'] = v['map'].reshape((r_raw_data * c_raw_data, n_slices), order='F')
            restrict[k]['dict'] = v['dict'][:, np.newaxis, :]

    num_batches = np.ceil(norm_data.shape[1] / batch_size).astype(int)
    padding = num_batches * batch_size - norm_data.shape[1]

    if padding > 0:
        norm_data = np.pad(norm_data, ((0, 0), (0, padding), (0, 0)), mode='constant', constant_values=0)
    else:
        padding = 0

    n_data_batched = norm_data.reshape(-1, num_batches, batch_size, n_slices).astype(np.float32)
    n_data_batched = np.transpose(n_data_batched, (1, 2, 0, 3)) # (num_batches, batch_size, n_iter, n_slices)

    if restrict is not None:
        # constraint_masks = {}
        for k, v in restrict.items():
            if padding > 0:
                v['map'] = np.pad(v['map'], ((0, padding), (0, 0)), mode='constant', constant_values=0)
            restrict[k]['map'] = v['map'].reshape(-1, num_batches, batch_size, n_slices)
            restrict[k]['map'] = np.transpose(restrict[k]['map'], (1, 2, 0, 3))

    n2d_pixels = r_raw_data * c_raw_data
    dps, dps_indexes = _dp_process_np(n_data_batched, norm_dict, slices_to_process, n2d_pixels+padding, n_slices, restrict)
    dps, dps_indexes = dps[:n2d_pixels, :].reshape(r_raw_data, c_raw_data, n_slices, order='F'), dps_indexes[:n2d_pixels, :].reshape(r_raw_data, c_raw_data, n_slices, order='F')

    quant_maps['dp'] = dps
    quant_maps['dps_indexes'] = dps_indexes
    quant_maps['t1w'] = dictionary['t1w'].flatten()[dps_indexes.astype(int)]
    quant_maps['t2w'] = dictionary['t2w'].flatten()[dps_indexes.astype(int)]

    if 'fs_0' in dictionary.keys() and dictionary['fs_0'].shape[1] > 1:
        quant_maps['fs'] = dictionary['fs_0'].flatten()[dps_indexes.astype(int)]
        quant_maps['ksw'] = dictionary['ksw_0'].flatten()[dps_indexes.astype(int)]

    if 'fm' in dictionary.keys() and dictionary['fm'].shape[1] > 1:
        quant_maps['fm'] = dictionary['fm'].flatten()[dps_indexes.astype(int)]
        quant_maps['kss'] = dictionary['kss'].flatten()[dps_indexes.astype(int)]

    if 'rel_b1' in dictionary.keys() and dictionary['rel_b1'].shape[1] > 1:
        quant_maps['rel_b1'] = dictionary['rel_b1'].flatten()[dps_indexes.astype(int)]
        
    if 'b0_inhom' in dictionary.keys() and dictionary['b0_inhom'].shape[1] > 1:
        quant_maps['b0_inhom'] = dictionary['b0_inhom'].flatten()[dps_indexes.astype(int)]
    
    if 't2star' in dictionary.keys() and dictionary['t2star'].shape[1] > 1 and cfg is not None:
        t2star = dictionary['t2star'].flatten()[dps_indexes.astype(int)] + 1e-6
        t2dash = 1 / (1/t2star - 1/ quant_maps['t2w'])
        db0 = 1 / t2dash / (cfg['gamma']) / cfg['b0']
        quant_maps['t2star'] = t2star
        quant_maps['t2dash'] = t2dash
        quant_maps['db0'] = db0
    
    if 't2dash' in dictionary.keys() and dictionary['t2dash'].shape[1] > 1:
        quant_maps['t2dash'] = dictionary['t2dash'].flatten()[dps_indexes.astype(int)]

    return quant_maps