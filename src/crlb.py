import numpy as np
from itertools import product
from copy import copy
from numpy.linalg import inv, LinAlgError

def crb_calc(dictionary: dict = None, 
             signals: list = None,
             sigma:float = 0.008,
             norm:bool = True,
             reg:float = 1e-3,
             verbose:bool = True,
             t1t2_known:bool = True):
    '''
    Function to calculate Cramer-Rao Lower Bound (CRB).
    It helps to estimate the quantification accuracy for a given MRF dictionary
    :param dictionary: MRF dictionary without signal key
    :param signals: signal array corresponding to dictionary
    :param sigma: standard deviation of the noise
    :param norm: to normalize CRB or not (sqrt(CRB(theta)) / theta) <- shows relative error
    :param reg: regularization coefficient to avoid singular matrix
    :param verbose: print CRB matrix and sensitivity
    :param t1t2_known: T1/T2 keys ('t1*', 't2*') stay grid axes but are not estimated (FIM only for the rest)
    :return: CRB matrix size of (p,p) where p is number of differentiable parameters in dictionary
    '''
    assert dictionary is not None and signals is not None, 'dictionary and signals must be defined'

    f_dict = {}
    keys = list(dictionary.keys())
    vals = list(dictionary.values())

    vals = np.squeeze(vals)

    # dict to func-like dict
    for i in range(len(vals[0])):
        value = []
        for j, k in enumerate(keys):
            value.append(vals[j][i])
        value = tuple(value)
        f_dict[value] = signals[i]

    d_idx = {k: i for i, k in enumerate(keys)}

    # Find unique values for every variable
    unique_vals = {}
    idxs = {}
    for k, v in dictionary.items():
        unique_vals[k] = np.unique(v)
        idxs[k] = 0

    # Identify differentiable variables
    diff_vars = []
    num_points = 1
    for k, v in unique_vals.items():
        if len(v) > 1:
            diff_vars.append(k)
            num_points *= len(v)

    # Fixed index of every grid point (C order over the varied keys), shared by all rows of J
    stride, s = {}, 1
    for k in reversed(diff_vars):
        stride[k] = s
        s *= len(unique_vals[k])
    pos = {k: {val: i for i, val in enumerate(unique_vals[k])} for k in diff_vars}
    if t1t2_known:
        diff_vars = [k for k in diff_vars if not k.startswith(('t1', 't2'))]

    # Calculate Jacobian
    num_all = len(unique_vals.keys())
    num_dvars = len(diff_vars)
    sig_len = len(signals[0])
    
    # J = np.ones((num_dvars, num_points, sig_len)) * 1e6
    # J = np.zeros((num_dvars, num_points, sig_len))
    J = np.full((num_dvars, num_points, sig_len), np.nan)

    for_norm = np.ones((num_dvars, num_points))
    for dvar_i, dvar in enumerate(diff_vars):
        d = copy(unique_vals)
        d.pop(dvar, None)

        for v in product(*d.values()):
            base = sum(pos[k][x] * stride[k] for k, x in zip(d.keys(), v) if k in stride)
            values0 = list(v)
            values1 = list(v)
            n_dvar = len(unique_vals[dvar])
            for i_dvar in range(n_dvar):
                if i_dvar == 0:
                    x0 = unique_vals[dvar][i_dvar]
                    x1 = unique_vals[dvar][i_dvar + 1]
                elif i_dvar == n_dvar - 1:
                    x0 = unique_vals[dvar][i_dvar - 1]
                    x1 = unique_vals[dvar][i_dvar]
                else:
                    x0 = unique_vals[dvar][i_dvar - 1]
                    x1 = unique_vals[dvar][i_dvar + 1]

                if len(values0) < num_all:
                    values0.insert(d_idx[dvar], x0)
                    values1.insert(d_idx[dvar], x1)
                else:
                    values0[d_idx[dvar]] = x0
                    values1[d_idx[dvar]] = x1

                y0 = f_dict[tuple(values0)]
                y1 = f_dict[tuple(values1)]

                point = base + i_dvar * stride[dvar]
                J[dvar_i, point, :] = (y1 - y0) / (x1 - x0)
                for_norm[dvar_i, point] = unique_vals[dvar][i_dvar]
                
    # if np.isnan(J).any():
        # print("WARNING: Some elements of J are not calculated.")
        # indices = np.where(np.isnan(J))
        # print("Uncomputed indices:", indices)
    assert not np.isnan(J).any(), (
        f"Some elements of J are not calculated\n"
        f"Uncomputed indices: {np.where(np.isnan(J))}"
    )

    CRB = np.zeros((num_points, num_dvars, num_dvars))
    # J = J / np.sqrt(sig_len)
    for i in range(num_points):
        I_ij = np.matmul(J[:, i, :], J[:, i, :].T) / sigma ** 2
        try:
            V_ij = inv(I_ij)
        except LinAlgError:
            if verbose:
                print('WARNING: I_ij is a singular matrix.')
                print(I_ij)
                print(f'WARNING: Using regularization with {reg} coefficient.')
            V_ij = inv(I_ij + reg * np.eye(*I_ij.shape))
        
        if norm:
            # Prevent division by zero
            norm_factors = for_norm[:, i] ** 2 + 1e-15
            CRB[i] = V_ij / norm_factors[:, np.newaxis]
        else:
            CRB[i] = V_ij

    mCRB = np.mean(CRB, axis=0)
    meCRB = np.median(CRB, axis=0)

    if verbose:
        print('Mean CRB matrix: \n', mCRB)
        print('Median CRB matrix: \n', meCRB)

        if norm:
            print('Normalized CRLB for diagonal elements (sensitivity), %: ')
            print(dict(zip(diff_vars, [mCRB[i, i] * 100 for i in range(num_dvars)])))
        else:
            print('Cramer Rao Lower Bound for diagonal elements: ')
            print(dict(zip(diff_vars, [mCRB[i, i] for i in range(num_dvars)])))

    return np.abs(CRB), diff_vars
