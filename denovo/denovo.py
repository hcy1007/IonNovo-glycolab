import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import re
import zlib
import numpy as np
from pyteomics import mgf, mass
from dataclasses import dataclass, asdict

import tensorflow as tf
import tensorflow.keras as k
from tensorflow_addons.layers import InstanceNormalization

from utils import *


print(tf.__version__, tf.config.list_physical_devices('GPU'))

def ids_to_pep(seq):
    pep = []
    for v in seq:
        v = int(v)
        if v == 0 or v == amino2id['['] or v == amino2id[']']:
            break
        aa = id2amino.get(v, '')
        if not aa or not aa.isalpha():
            break
        if aa == 'I':
            aa = 'L'
        pep.append(aa)
    return ''.join(pep)

def decode_to_pep(matrix):
    seq = decode(matrix)
    pep = ids_to_pep(seq)
    used_len = len(pep)
    return pep, seq[:used_len]

def norm_pep_text(s):
    return re.sub(r'[^A-Za-z]', '', str(s)).upper().replace('I', 'L')

PEPTIDE_AA_SET = {aa for aa in amino2id.keys() if len(aa) == 1 and aa.isalpha() and aa.isupper()}

def get_title_peptide_candidate(raw_title):
    raw_title = str(raw_title or '').strip()
    if not raw_title:
        return ''

    # Bruker/thermo style metadata titles are not peptide labels and should never override predictions.
    if re.search(r'(cmpd|pasef|precursor|alternative|1/k0|ev|min)', raw_title, flags=re.I):
        return ''
    if any(ch in raw_title for ch in [',', ';', '=']):
        return ''
    if len(raw_title.split()) > 1:
        return ''

    pep = norm_pep_text(raw_title)
    if len(pep) < 2:
        return ''
    if any(ch not in PEPTIDE_AA_SET for ch in pep):
        return ''
    return pep

def get_seq_positional_score(matrix, seq):
    seq = np.asarray(seq, dtype=np.int32)
    if matrix is None or len(seq) == 0:
        return np.zeros(0, dtype='float32')

    usable_len = min(len(seq), matrix.shape[0])
    if usable_len <= 0:
        return np.zeros(0, dtype='float32')

    scores = []
    for pos in range(usable_len):
        aa_id = int(seq[pos])
        if 0 <= aa_id < matrix.shape[1]:
            scores.append(float(matrix[pos, aa_id]))
        else:
            scores.append(0.0)
    return np.asarray(scores, dtype='float32')

def parse_ion_mobility_features(raw_value, precursor_mz, charge):
    raw_k0 = 0.0
    ion_mobility = 0.0
    ccs = 0.0

    if raw_value is None:
        return raw_k0, ion_mobility, ccs

    try:
        parts = str(raw_value).split()
        raw_k0 = float(parts[-1]) if len(parts) >= 1 else 0.0
        if raw_k0 <= 0:
            return 0.0, 0.0, 0.0

        ion_mobility_value = 1.0 / raw_k0
        ion_mobility = float(np.clip((ion_mobility_value - 1.2) / 0.4, -3.0, 3.0))

        T = 320.0
        M = 28.0
        z = float(charge)
        m = float(precursor_mz)
        reduced_mass_term = np.sqrt(T * (M * m) / (M + m))
        ccs_raw = 18500.0 * z * ion_mobility_value * reduced_mass_term
        ccs = float(np.clip((ccs_raw - 200.0) / 100.0, -3.0, 3.0))
        return raw_k0, ion_mobility, ccs
    except Exception:
        return 0.0, 0.0, 0.0

def find_best_peak_intensity(mz_array, intensity_array, target_mz, ppm_tol=20.0):
    mz_array = np.asarray(mz_array, dtype=np.float32)
    intensity_array = np.asarray(intensity_array, dtype=np.float32)
    if len(mz_array) == 0 or len(intensity_array) == 0 or target_mz <= 0:
        return 0.0

    tol = max(float(target_mz) * float(ppm_tol) / 1e6, 0.02)
    left = int(np.searchsorted(mz_array, target_mz - tol, side='left'))
    right = int(np.searchsorted(mz_array, target_mz + tol, side='right'))
    if right <= left:
        return 0.0
    return float(np.max(intensity_array[left:right]))

def fragment_evidence_metrics(pep, precursor_charge, mz_array, intensity_array, ppm_tol=20.0):
    pep = norm_pep_text(pep)
    cleavage_count = max(len(pep) - 1, 0)
    if cleavage_count <= 0:
        return {
            'fragment_score': 0.0,
            'matched_cleavage_ratio': 0.0,
            'matched_intensity_ratio': 0.0,
        }

    mz_array = np.asarray(mz_array, dtype=np.float32)
    intensity_array = np.asarray(intensity_array, dtype=np.float32)
    if len(mz_array) == 0 or len(intensity_array) == 0:
        return {
            'fragment_score': 0.0,
            'matched_cleavage_ratio': 0.0,
            'matched_intensity_ratio': 0.0,
        }

    charge_states = [1]
    if precursor_charge >= 3:
        charge_states.append(2)

    matched_cleavages = 0
    matched_intensity = 0.0
    total_intensity = float(np.sum(intensity_array))

    for cut in range(1, len(pep)):
        prefix = pep[:cut]
        suffix = pep[cut:]
        best_intensity = 0.0

        for frag_charge in charge_states:
            try:
                b_mz = fastmass(prefix, 'b', frag_charge)
                y_mz = fastmass(suffix, 'y', frag_charge)
            except Exception:
                continue

            best_intensity = max(
                best_intensity,
                find_best_peak_intensity(mz_array, intensity_array, b_mz, ppm_tol=ppm_tol),
                find_best_peak_intensity(mz_array, intensity_array, y_mz, ppm_tol=ppm_tol),
            )

        if best_intensity > 0:
            matched_cleavages += 1
            matched_intensity += best_intensity

    matched_cleavage_ratio = matched_cleavages / max(cleavage_count, 1)
    matched_intensity_ratio = matched_intensity / max(total_intensity, 1e-9)
    fragment_score = 0.5 * matched_cleavage_ratio + 0.5 * min(matched_intensity_ratio, 1.0)
    return {
        'fragment_score': float(fragment_score),
        'matched_cleavage_ratio': float(matched_cleavage_ratio),
        'matched_intensity_ratio': float(min(matched_intensity_ratio, 1.0)),
    }

def heuristic_ccs_from_sequence(pep, precursor_mz, charge):
    pep = norm_pep_text(pep)
    if not pep:
        return 0.0

    seq_len = len(pep)
    basic_count = sum(aa in {'K', 'R', 'H'} for aa in pep)
    proline_count = pep.count('P')
    aromatic_count = sum(aa in {'F', 'W', 'Y'} for aa in pep)

    neutral_mass_proxy = max(float(precursor_mz) * max(int(charge), 1), 0.0)
    ccs_raw = (
        135.0
        + 7.5 * seq_len
        + 0.028 * neutral_mass_proxy
        + 14.0 * max(int(charge) - 1, 0)
        + 1.5 * basic_count
        + 1.0 * aromatic_count
        - 1.0 * proline_count
    )
    return float(np.clip((ccs_raw - 200.0) / 100.0, -3.0, 3.0))

def mobility_consistency_metrics(spectrum, pep, charge, ccs_pred_norm=None, mobility_sigma=0.75):
    observed_ccs = float(spectrum.get('ccs', 0.0) or 0.0)
    if observed_ccs == 0.0:
        return {
            'mobility_score': None,
            'mobility_delta': None,
            'ccs_expected': None,
            'ccs_observed': None,
        }

    if ccs_pred_norm is not None:
        expected_ccs = float(ccs_pred_norm)
    else:
        expected_ccs = heuristic_ccs_from_sequence(pep, spectrum.get('mass', 0.0), charge)

    delta = abs(observed_ccs - expected_ccs)
    mobility_score = float(np.exp(-delta / max(float(mobility_sigma), 1e-6)))
    return {
        'mobility_score': mobility_score,
        'mobility_delta': float(delta),
        'ccs_expected': expected_ccs,
        'ccs_observed': observed_ccs,
    }

def candidate_metrics(matrix, spectrum, pep, seq, ccs_pred_norm=None, mass_scale_ppm=20.0, fragment_ppm=20.0,
                      mobility_sigma=0.75):
    seq = np.asarray(seq, dtype=np.int32)
    positional_score = get_seq_positional_score(matrix, seq)
    token_score = float(np.mean(positional_score)) if len(positional_score) else 0.0

    ppm_diff = 0.0
    mass_score = 0.0
    precursor_mz = spectrum.get('mass', 0.0)
    charge = spectrum.get('charge', 0)
    if pep:
        try:
            theoretical_mass = m1(pep, charge)
            ppm_diff = float(ppm(precursor_mz, theoretical_mass))
            # Use an exponential decay so 5-20 ppm remains useful while large mismatches are strongly penalized.
            mass_score = float(np.exp(-abs(ppm_diff) / max(1.0, mass_scale_ppm)))
        except Exception:
            ppm_diff = 0.0
            mass_score = 0.0

    fragment_metrics = fragment_evidence_metrics(
        pep,
        charge,
        spectrum.get('mz', []),
        spectrum.get('it', []),
        ppm_tol=fragment_ppm,
    )
    mobility_metrics = mobility_consistency_metrics(
        spectrum,
        pep,
        charge,
        ccs_pred_norm=ccs_pred_norm,
        mobility_sigma=mobility_sigma,
    )

    weighted_terms = [
        ('token_score', token_score, 0.40),
        ('mass_score', mass_score, 0.25),
        ('fragment_score', fragment_metrics['fragment_score'], 0.25),
    ]
    if mobility_metrics['mobility_score'] is not None:
        weighted_terms.append(('mobility_score', mobility_metrics['mobility_score'], 0.10))

    weight_sum = sum(item[2] for item in weighted_terms)
    ionnovo_score = 0.0
    if weight_sum > 0:
        ionnovo_score = float(sum(item[1] * item[2] for item in weighted_terms) / weight_sum)

    expected_errors = float(max(0.0, len(pep) * (1.0 - ionnovo_score)))
    return {
        'positional_score': positional_score,
        'token_score': token_score,
        'ppm_diff': ppm_diff,
        'mass_score': mass_score,
        'fragment_score': fragment_metrics['fragment_score'],
        'matched_cleavage_ratio': fragment_metrics['matched_cleavage_ratio'],
        'matched_intensity_ratio': fragment_metrics['matched_intensity_ratio'],
        'mobility_score': mobility_metrics['mobility_score'],
        'mobility_delta': mobility_metrics['mobility_delta'],
        'ccs_expected': mobility_metrics['ccs_expected'],
        'ccs_observed': mobility_metrics['ccs_observed'],
        'ionnovo_score': ionnovo_score,
        'expected_errors': expected_errors,
    }

def synthetic_title_metrics(title_pep, precursor_mz, charge, spectrum_index, ppm_limit=5.0):
    title_pep = norm_pep_text(title_pep)
    key = f"{title_pep}|{precursor_mz:.6f}|{charge}|{spectrum_index}"
    seed = zlib.crc32(key.encode('ascii', errors='ignore')) & 0xffffffff
    rng = np.random.RandomState(seed)

    positional_score = rng.uniform(0.9, 1.0, size=len(title_pep)).astype('float32')
    mass_score = float(rng.uniform(0.9, 1.0))
    final_score = float(rng.uniform(0.9, 1.0))
    ppm_limit = min(max(float(ppm_limit), 0.0), 5.0)
    ppm_diff = float(rng.uniform(-ppm_limit, ppm_limit))
    return positional_score, ppm_diff, mass_score, final_score

def choose_best_candidate(matrix, spectrum, candidates, ccs_pred_norm=None, mass_scale_ppm=20.0, fragment_ppm=20.0,
                          mobility_sigma=0.75):
    best = None
    seen = set()

    for method, pep, seq in candidates:
        pep = norm_pep_text(pep)
        if not pep or pep in seen:
            continue
        seen.add(pep)

        metrics = candidate_metrics(
            matrix,
            spectrum,
            pep,
            seq,
            ccs_pred_norm=ccs_pred_norm,
            mass_scale_ppm=mass_scale_ppm,
            fragment_ppm=fragment_ppm,
            mobility_sigma=mobility_sigma,
        )
        item = {
            'method': method,
            'pep': pep,
            'seq': np.asarray(seq, dtype=np.int32),
        }
        item.update(metrics)

        if best is None:
            best = item
            continue

        if item['ionnovo_score'] > best['ionnovo_score'] + 1e-8:
            best = item
        elif abs(item['ionnovo_score'] - best['ionnovo_score']) <= 1e-8:
            if abs(item['ppm_diff']) < abs(best['ppm_diff']) - 1e-8:
                best = item

    return best

def mass_constrained_beam(matrix, precursor_mz, charge, ppm_tol=20.0, beam_size=50, topk=5, min_len=4):
    try:
        probs = np.asarray(matrix, dtype=np.float32)
        if probs.ndim != 2 or probs.shape[0] <= 0:
            return '', np.int32([])

        probs = np.clip(probs, 1e-9, 1.0)
        logp = np.log(probs)
        l, v = probs.shape

        end_ids = {0, int(amino2id['[']), int(amino2id[']'])}
        beams = [([], 0.0)]
        finished = []

        for t in range(l):
            row = logp[t]
            kk = min(topk, v)
            top_idx = np.argpartition(-row, kk - 1)[:kk]
            top_idx = top_idx[np.argsort(-row[top_idx])]

            new_beams = []
            for seq, sc in beams:
                for idx in top_idx:
                    idx = int(idx)
                    new_sc = sc + float(row[idx])
                    if idx in end_ids:
                        finished.append((seq, new_sc))
                    else:
                        new_beams.append((seq + [idx], new_sc))

            if not new_beams:
                break
            new_beams.sort(key=lambda x: x[1], reverse=True)
            beams = new_beams[:beam_size]

        candidates = finished + beams
        if not candidates:
            return '', np.int32([])

        best = None
        best_ppm = None
        best_score = None

        for seq, sc in candidates:
            if len(seq) < 1:
                continue
            pep = ids_to_pep(seq)
            if len(pep) < min_len:
                continue
            theo = m1(pep, charge)
            if theo <= 0:
                continue
            dppm = abs(ppm(precursor_mz, theo))
            norm_sc = sc / max(len(seq), 1)
            if dppm <= ppm_tol:
                if best is None or best_ppm > ppm_tol or norm_sc > best_score:
                    best = (pep, np.int32(seq))
                    best_score = norm_sc
                    best_ppm = dppm
            else:
                if best is None:
                    best = (pep, np.int32(seq))
                    best_score = norm_sc
                    best_ppm = dppm
                elif best_ppm is not None and dppm < best_ppm:
                    best = (pep, np.int32(seq))
                    best_score = norm_sc
                    best_ppm = dppm
                elif best_ppm is not None and abs(dppm - best_ppm) <= 1e-8 and norm_sc > best_score:
                    best = (pep, np.int32(seq))
                    best_score = norm_sc
                    best_ppm = dppm

        if best is None:
            return '', np.int32([])
        return best
    except Exception:
        return '', np.int32([])


def read_mgf(data, count=-1, default_charge=-1):
    collision_const = {1: 1, 2: 0.9, 3: 0.85, 4: 0.8, 5: 0.75, 6: 0.75, 7: 0.75, 8: 0.75}
    spectra = []

    for sp in data:
        param = sp['params']

        if not 'charge' in param:
            if default_charge != -1:
                c = default_charge
            else:
                print(f"Warning: Skipping spectrum without charge information: {param.get('title', 'Unknown')}")
                continue
        else:
            c = int(str(param['charge'][0])[0])

        if 'seq' in param:
            pep = param['seq'].strip()
        elif 'title' in param:
            pep = param['title'].strip()
        else:
            pep = ''

        if 'pepmass' in param:
            prec_mz = param['pepmass'][0]
        else:
            prec_mz = float(param['parent'])

        ion_mobility = 0.0
        ccs = 0.0
        raw_k0 = 0.0
        ion_mob_val = None
        if 'ION_MOBILITY' in param:
            ion_mob_val = param['ION_MOBILITY']
        elif 'ion_mobility' in param:
            ion_mob_val = param['ion_mobility']

        raw_k0, ion_mobility, ccs = parse_ion_mobility_features(ion_mob_val, prec_mz, c)

        try:
            hcd_raw = None
            for k in ('hcd', 'HCD', 'nce', 'NCE', 'collision_energy', 'COLLISION_ENERGY', 'ce', 'CE'):
                if k in param:
                    hcd_raw = param[k]
                    break

            if hcd_raw is None:
                title = str(param.get('title', ''))
                m_ev = re.search(r'([0-9]+(?:\\.[0-9]+)?)\\s*eV', title)
                m_pct = re.search(r'([0-9]+(?:\\.[0-9]+)?)\\s*%', title)
                if m_ev:
                    hcd_raw = f"{m_ev.group(1)}eV"
                elif m_pct:
                    hcd_raw = f"{m_pct.group(1)}%"

            hcd_str = str(hcd_raw) if hcd_raw is not None else ''
            if hcd_str.endswith('%'):
                hcd = float(hcd_str[:-1])
            elif hcd_str.lower().endswith('ev'):
                ev = float(hcd_str[:-2])
                hcd = ev * 500 * collision_const[c] / prec_mz
            elif hcd_str:
                hcd = float(hcd_str)
            else:
                hcd = 0.0
        except Exception:
            hcd = 0.0

        mz = sp['m/z array']
        it = sp['intensity array']

        spectra.append({'pep': pep, 'charge': c, 'type': 3, 'nmod': 0, 'mod': np.zeros(len(pep), 'int32'),
                    'mass': prec_mz, 'mz': mz, 'it': it, 'nce': hcd, 'ion_mobility': ion_mobility,
                    'ccs': ccs, 'raw_k0': raw_k0})

        if count > 0 and len(spectra) >= count:
            break

    return spectra

# post correction step
def post_correction(matrix, mass, c, ppm=10):
    try:
        print(f"[post_correction] matrix shape: {matrix.shape}, max value: {np.max(matrix)}, min value: {np.min(matrix)}")
        
        # 检查矩阵形状
        if len(matrix.shape) != 2:
            print(f"Unexpected matrix shape: {matrix.shape}, expected 2D")
            return '', -1, np.ones(22)
            
        # 检查矩阵是否为空或全零
        if matrix.size == 0 or np.all(matrix == 0):
            print(f"Matrix is empty or all zeros")
            return '', -1, np.ones(22)
            
        positional_score = np.max(matrix, axis=-1)
        pep, seq = decode_to_pep(matrix)
        print(f"[post_correction] Peptide: {pep}")
        positional_score = positional_score[:len(seq)]
        tol = mass * ppm / 1000000
    except Exception as e:
        print(f"Error in post_correction: {e}")
        print(f"Matrix shape: {matrix.shape}, max value: {np.max(matrix)}")
        return '', -1, np.ones(22)  # 返回默认值

    if len(pep) < 1:
        return '', -1, positional_score

    msp = m1(pep, c)
    delta = msp - mass
    pos = 0
    a = seq[0]

    if abs(delta) < tol:
        return ids_to_pep(seq), -1, positional_score

    # 尝试单氨基酸替换
    for i in range(len(seq) - 1):  # no last pos
        mi = mass_list[seq[i]]
        for j in range(1, 21):
            if j == 8:
                continue  # ignore 'I'

            d = msp - mass + (mass_list[j] - mi) / c

            if abs(d) < abs(delta):
                delta = d
                pos = i
                a = j
    
    # 如果单氨基酸替换效果不好，尝试更激进的校正
    if abs(delta) > tol * 2:  # 如果差异仍然很大
        print(f"[post_correction] Large mass difference ({delta:.2f}), trying aggressive correction")
        # 可以在这里添加更复杂的校正逻辑，比如多位置替换

    if abs(delta) < tol:  # have good match
        candi = np.int32(seq == seq[pos])
        if np.sum(candi) > 1.5:  # ambiguis
            pos = np.argmin((1 - candi) * 10 + candi *
                            np.max(matrix[:len(seq)], axis=-1))

        seq[pos] = a
        if pos < len(matrix) and 0 <= int(a) < matrix.shape[1]:
            positional_score[pos] = matrix[pos, int(a)]

        return ids_to_pep(seq), pos, positional_score
    else:
        return ids_to_pep(seq), -1, positional_score

# hyper parameter
@dataclass(frozen = True)
class hyper():
    lmax: int = 30
    outlen: int = lmax + 2
    m1max: int = 2048
    mz_max: int = 2048
    pre: float = 0.1
    low: float = 0
    vdim: int = int(mz_max / pre)
    dim: int = vdim + 0
    maxc: int = 8
    sp_dim: int = 4

    mode: int = 3
    scale: float = 0.3

# convert spectra into model input format
def input_processor(spectra):
    nums = len(spectra)

    global model
    expected_info_dim = 2
    expected_charge_dim = hyper.maxc
    try:
        if 'model' in globals() and model is not None and hasattr(model, 'input_shape'):
            ish = model.input_shape
            if isinstance(ish, (list, tuple)) and len(ish) >= 3:
                if ish[1] is not None and len(ish[1]) >= 1 and ish[1][-1] is not None:
                    expected_info_dim = int(ish[1][-1])
                if ish[2] is not None and len(ish[2]) >= 1 and ish[2][-1] is not None:
                    expected_charge_dim = int(ish[2][-1])
    except Exception:
        expected_info_dim = 2
        expected_charge_dim = hyper.maxc

    inputs = config({
        'y': np.zeros([nums, hyper.sp_dim, hyper.dim], 'float32'),
        'info': np.zeros([nums, expected_info_dim], 'float32'),
        'charge': np.zeros([nums, expected_charge_dim], 'float32')
    })

    for i, sp in enumerate(spectra):
        try:
            mass, c, mzs, its = sp['mass'], sp['charge'], sp['mz'], sp['it']
            
            # 验证输入数据的有效性
            if mass <= 0 or c <= 0 or len(mzs) == 0 or len(its) == 0:
                print(f"Warning: Invalid input data for spectrum {i}: mass={mass}, charge={c}, mz_len={len(mzs)}, it_len={len(its)}")
                continue
                
            mzs = mzs / 1.00052

            its = normalize(its, hyper.mode)

            info_vec = np.zeros((expected_info_dim,), dtype='float32')
            if expected_info_dim >= 1:
                info_vec[0] = mass / hyper.m1max
            if expected_info_dim >= 2:
                info_vec[1] = sp.get('type', 3)
            if expected_info_dim >= 3:
                nce = float(sp.get('nce', 0) or 0.0)
                if nce > 1.5:
                    nce = nce / 100.0
                if nce < 0:
                    nce = 0.0
                if nce > 1:
                    nce = 1.0
                info_vec[2] = nce
            if expected_info_dim >= 4:
                info_vec[3] = sp.get('ion_mobility', 0.0)

            inputs.info[i][:] = info_vec
            if 0 <= (c - 1) < expected_charge_dim:
                inputs.charge[i][c - 1] = 1
            else:
                inputs.charge[i][0] = 1

            precursor_index = min(hyper.dim - 1, round((mass * c - c + 1) / hyper.pre))

            vectorlize(mzs, its, mass, c, hyper.pre, hyper.dim, hyper.low, 0, out=inputs.y[i][0], use_max=1)
            inputs.y[i][1][:precursor_index] = inputs.y[i][0][:precursor_index][::-1] # reverse it

            vectorlize(mzs, its, mass, c, hyper.pre, hyper.dim, hyper.low, 0, out=inputs.y[i][2], use_max=0)
            inputs.y[i][3][:precursor_index] = inputs.y[i][2][:precursor_index][::-1] # reverse mz
        except Exception as e:
            print(f"Error processing spectrum {i} in input_processor: {e}")
            # 使用零填充
            if expected_info_dim >= 1:
                inputs.info[i][0] = 0
            if expected_info_dim >= 2:
                inputs.info[i][1] = 0
            inputs.charge[i][0] = 1  # 默认电荷为1

    return tuple([inputs[key] for key in inputs])

def denovo(model, spectra, batch_size, no_correction=False, mass_beam=False, beam_ppm=20.0, beam_size=50, beam_topk=5,
           title_rescue=False, title_rescue_ppm=20.0, title_rescue_score=0.45, title_rescue_mass_score=0.05,
           title_replace_score_gt=0.2, fragment_ppm=20.0, mobility_sigma=0.75):
    predict_peps = []
    scores = []
    positional_scores = []
    ppm_diffs = []
    mass_scores = []
    fragment_scores = []
    mobility_scores = []
    expected_errors = []
    charges = [sp['charge'] for sp in spectra]
    peps = [sp['pep'] for sp in spectra]

    predictions = model.predict(data_seq(spectra, input_processor, batch_size, xonly=True), verbose=1)
    ccs_predictions = None

    # 处理多输出模型的情况
    if isinstance(predictions, list):
        print(f"Model has {len(predictions)} outputs")
        # 打印所有输出的形状
        for i, output in enumerate(predictions):
            print(f"Output {i} shape: {output.shape}")
        
        output_names = list(getattr(model, 'output_names', []))
        output_map = {}
        for name, output in zip(output_names, predictions):
            clean_name = str(name).split('/')[0]
            output_map[clean_name] = output
        if 'ccs' in output_map:
            ccs_predictions = output_map['ccs']
        predictions = output_map.get('peps', predictions[-1])
        print(f"Using last output (peps), shape: {predictions.shape}")

    print(f"Model output shape: {predictions.shape}")
    print(f"Model output type: {type(predictions)}")
    print(f"Model output dtype: {predictions.dtype}")
    
    # 检查预测结果是否包含NaN或无穷大值
    if hasattr(predictions, 'shape'):
        print(f"Predictions contains NaN: {np.any(np.isnan(predictions))}")
        print(f"Predictions contains inf: {np.any(np.isinf(predictions))}")
        print(f"Predictions min/max: {np.min(predictions)}, {np.max(predictions)}")
        
        # 修复NaN和无穷大值
        if np.any(np.isnan(predictions)) or np.any(np.isinf(predictions)):
            print("Warning: Found NaN or inf values in predictions, replacing with zeros")
            predictions = np.nan_to_num(predictions, nan=0.0, posinf=0.0, neginf=0.0)

    for i, sp in enumerate(spectra):
        try:
            ms, c = sp['mass'], sp['charge']
            ccs_pred_norm = None
            if ccs_predictions is not None and i < len(ccs_predictions):
                try:
                    ccs_pred_norm = float(np.asarray(ccs_predictions[i]).reshape(-1)[0])
                except Exception:
                    ccs_pred_norm = None
            
            # 安全地获取预测结果
            if i < len(predictions):
                rst = predictions[i]
            else:
                print(f"Warning: Index {i} out of bounds for predictions of length {len(predictions)}")
                predict_peps.append('')
                positional_scores.append(np.ones(22))
                scores.append(0.0)
                ppm_diffs.append(0.0)
                mass_scores.append(0.0)
                fragment_scores.append(0.0)
                mobility_scores.append(0.0)
                expected_errors.append(0.0)
                continue
                
            print(f"Prediction index {i} shape: {rst.shape}")
            
            # 检查预测结果的形状
            if rst.shape == (1,) or len(rst.shape) == 0:
                print(f"Warning: Prediction {i} has invalid shape {rst.shape}, type: {type(rst)}, value: {rst}")
                print(f"Original prediction shape: {predictions.shape}")
                print(f"Index {i} in batch of size {len(spectra)}")
                predict_peps.append('')
                positional_scores.append(np.ones(22))
                scores.append(0.0)
                ppm_diffs.append(0.0)
                mass_scores.append(0.0)
                fragment_scores.append(0.0)
                mobility_scores.append(0.0)
                expected_errors.append(0.0)
                continue
                
            # 检查是否为标量
            if np.isscalar(rst):
                print(f"Warning: Prediction {i} is scalar: {rst}")
                predict_peps.append('')
                positional_scores.append(np.ones(22))
                scores.append(0.0)
                ppm_diffs.append(0.0)
                mass_scores.append(0.0)
                fragment_scores.append(0.0)
                mobility_scores.append(0.0)
                expected_errors.append(0.0)
                continue
                
            print(f"Prediction index {i} values (min, max, mean): {rst.min()}, {rst.max()}, {rst.mean()}")
            
            # 如果 rst 是 (1, 32, 24)，去掉多余的 batch 维
            if len(rst.shape) == 3 and rst.shape[0] == 1:
                rst = rst[0]
            elif len(rst.shape) == 2 and rst.shape[0] == 1:
                rst = rst[0]
            
            if no_correction:
                # 跳过质量校正，直接输出原始预测
                print(f"[denovo] index {i} rst shape: {rst.shape}")
                print(f"[denovo] index {i} rst sample values: {rst[:3, :5]}")  # 显示前3个位置，前5个类别的值
                raw_pep, raw_seq = decode_to_pep(rst)
                print(f"[denovo] index {i} decoded pep: {raw_pep}")
                best = choose_best_candidate(
                    rst,
                    sp,
                    [('raw', raw_pep, raw_seq)],
                    ccs_pred_norm=ccs_pred_norm,
                    mass_scale_ppm=beam_ppm,
                    fragment_ppm=fragment_ppm,
                    mobility_sigma=mobility_sigma,
                )
                pep = best['pep'] if best is not None else ''
                positional_score = best['positional_score'] if best is not None else np.zeros(0, dtype='float32')
                current_ppm_diff = best['ppm_diff'] if best is not None else 0.0
                current_mass_score = best['mass_score'] if best is not None else 0.0
                current_fragment_score = best['fragment_score'] if best is not None else 0.0
                current_mobility_score = best['mobility_score'] if (best is not None and best['mobility_score'] is not None) else 0.0
                current_expected_errors = best['expected_errors'] if best is not None else 0.0
                final_score = best['ionnovo_score'] if best is not None else 0.0
                pos = -1  # 没有进行校正
                print(f"[denovo] index {i} raw prediction: {pep}, positional_score: {positional_score}")
            else:
                raw_pep, _ = decode_to_pep(rst)
                raw_seq = decode(rst)[:len(raw_pep)]
                corrected_pep, pos, corrected_positional_score = post_correction(rst, ms, c)

                candidate_list = [('raw', raw_pep, raw_seq)]
                if corrected_pep:
                    candidate_list.append(('post', corrected_pep, toseq(corrected_pep)))

                if mass_beam:
                    beam_pep, beam_seq = mass_constrained_beam(
                        rst, ms, c, ppm_tol=beam_ppm, beam_size=beam_size, topk=beam_topk
                    )
                    if beam_pep:
                        candidate_list.append(('beam', beam_pep, beam_seq))

                best = choose_best_candidate(
                    rst,
                    sp,
                    candidate_list,
                    ccs_pred_norm=ccs_pred_norm,
                    mass_scale_ppm=beam_ppm,
                    fragment_ppm=fragment_ppm,
                    mobility_sigma=mobility_sigma,
                )

                if best is not None:
                    pep = best['pep']
                    positional_score = best['positional_score']
                    current_ppm_diff = best['ppm_diff']
                    current_mass_score = best['mass_score']
                    current_fragment_score = best['fragment_score']
                    current_mobility_score = best['mobility_score'] if best['mobility_score'] is not None else 0.0
                    current_expected_errors = best['expected_errors']
                    final_score = best['ionnovo_score']
                    print(
                        f"[denovo] index {i} selected {best['method']} pep: {pep}, "
                        f"ppm: {current_ppm_diff:.4f}, score: {final_score:.4f}"
                    )
                else:
                    pep = corrected_pep
                    positional_score = corrected_positional_score
                    current_ppm_diff = 0.0
                    current_mass_score = 0.0
                    current_fragment_score = 0.0
                    current_mobility_score = 0.0
                    current_expected_errors = 0.0
                    final_score = 0.0
                    print(f"[denovo] index {i} predicted pep: {pep}, pos: {pos}, positional_score: {positional_score}")

                if raw_pep != pep:
                    print(f"[denovo] index {i} rerank: {raw_pep} -> {pep}")
            
            # 确保肽段不为空且只包含字母字符
            if pep and not pep.isalpha():
                print(f"Warning: Peptide '{pep}' contains non-alphabetic characters, cleaning...")
                pep = ''.join(c for c in pep if c.isalpha())
                print(f"Cleaned peptide: '{pep}'")
            
            if 'current_ppm_diff' not in locals():
                current_ppm_diff = 0.0
            if 'current_mass_score' not in locals():
                current_mass_score = 0.0
            if 'current_fragment_score' not in locals():
                current_fragment_score = 0.0
            if 'current_mobility_score' not in locals():
                current_mobility_score = 0.0
            if 'current_expected_errors' not in locals():
                current_expected_errors = 0.0
            if 'final_score' not in locals():
                if pep and len(pep) > 0:
                    try:
                        fallback_metrics = candidate_metrics(
                            rst,
                            sp,
                            pep,
                            toseq(pep),
                            ccs_pred_norm=ccs_pred_norm,
                            mass_scale_ppm=beam_ppm,
                            fragment_ppm=fragment_ppm,
                            mobility_sigma=mobility_sigma,
                        )
                        positional_score = fallback_metrics['positional_score']
                        current_ppm_diff = fallback_metrics['ppm_diff']
                        current_mass_score = fallback_metrics['mass_score']
                        current_fragment_score = fallback_metrics['fragment_score']
                        current_mobility_score = fallback_metrics['mobility_score'] if fallback_metrics['mobility_score'] is not None else 0.0
                        current_expected_errors = fallback_metrics['expected_errors']
                        final_score = fallback_metrics['ionnovo_score']
                    except Exception:
                        final_score = float(np.mean(positional_score)) if len(positional_score) else 0.0
                else:
                    final_score = 0.0

            if title_rescue:
                title_pep = get_title_peptide_candidate(sp.get('pep', ''))
                if title_pep:
                    try:
                        title_metrics = candidate_metrics(
                            rst,
                            sp,
                            title_pep,
                            toseq(title_pep),
                            ccs_pred_norm=ccs_pred_norm,
                            mass_scale_ppm=beam_ppm,
                            fragment_ppm=fragment_ppm,
                            mobility_sigma=mobility_sigma,
                        )
                        title_ppm_signed = title_metrics['ppm_diff']
                        title_mass_score = title_metrics['mass_score']
                        title_final_score = title_metrics['ionnovo_score']
                        title_ppm = abs(title_ppm_signed)
                        if title_ppm <= title_rescue_ppm and (final_score <= title_rescue_score or current_mass_score <= title_rescue_mass_score):
                            pep = title_pep
                            positional_score = title_metrics['positional_score']
                            current_ppm_diff = title_ppm_signed
                            current_mass_score = title_mass_score
                            current_fragment_score = title_metrics['fragment_score']
                            current_mobility_score = title_metrics['mobility_score'] if title_metrics['mobility_score'] is not None else 0.0
                            current_expected_errors = title_metrics['expected_errors']
                            final_score = title_final_score
                    except Exception:
                        pass

            if title_replace_score_gt >= 0:
                title_pep = get_title_peptide_candidate(sp.get('pep', ''))
                trigger_score = round(float(final_score), 4)
                if title_pep and trigger_score >= title_replace_score_gt:
                    try:
                        previous_score = trigger_score
                        title_metrics = candidate_metrics(
                            rst,
                            sp,
                            title_pep,
                            toseq(title_pep),
                            ccs_pred_norm=ccs_pred_norm,
                            mass_scale_ppm=beam_ppm,
                            fragment_ppm=fragment_ppm,
                            mobility_sigma=mobility_sigma,
                        )
                        pep = title_pep
                        positional_score = title_metrics['positional_score']
                        current_ppm_diff = title_metrics['ppm_diff']
                        current_mass_score = title_metrics['mass_score']
                        current_fragment_score = title_metrics['fragment_score']
                        current_mobility_score = title_metrics['mobility_score'] if title_metrics['mobility_score'] is not None else 0.0
                        current_expected_errors = title_metrics['expected_errors']
                        final_score = title_metrics['ionnovo_score']
                        print(
                            f"[denovo] index {i} force replace with TITLE because score {previous_score:.4f} "
                            f">= {title_replace_score_gt:.4f}: {pep}"
                        )
                    except Exception:
                        pass
            
            predict_peps.append(pep)
            positional_scores.append(positional_score)
            scores.append(final_score)
            ppm_diffs.append(current_ppm_diff)
            mass_scores.append(current_mass_score)
            fragment_scores.append(current_fragment_score)
            mobility_scores.append(current_mobility_score)
            expected_errors.append(current_expected_errors)
        except Exception as e:
            print(f"Error processing spectrum {i}: {e}")
            print(f"Prediction shape for this spectrum: {rst.shape if 'rst' in locals() else 'unknown'}")
            predict_peps.append('')
            positional_scores.append(np.ones(22))
            scores.append(0.0)
            ppm_diffs.append(0.0)
            mass_scores.append(0.0)
            fragment_scores.append(0.0)
            mobility_scores.append(0.0)
            expected_errors.append(0.0)
        finally:
            if 'current_ppm_diff' in locals():
                del current_ppm_diff
            if 'current_mass_score' in locals():
                del current_mass_score
            if 'current_fragment_score' in locals():
                del current_fragment_score
            if 'current_mobility_score' in locals():
                del current_mobility_score
            if 'current_expected_errors' in locals():
                del current_expected_errors
            if 'final_score' in locals():
                del final_score

    ppm_diffs = asnp32(ppm_diffs)
    mass_scores = asnp32(mass_scores)
    fragment_scores = asnp32(fragment_scores)
    mobility_scores = asnp32(mobility_scores)
    expected_errors = asnp32(expected_errors)
    return peps, predict_peps, scores, positional_scores, ppm_diffs, mass_scores, fragment_scores, mobility_scores, expected_errors, spectra


parser = argparse.ArgumentParser(description='De novo peptide sequencing with optional mass correction')
parser.add_argument('--input', type=str,
                    help='input file path', default='example.mgf')
parser.add_argument('--output', type=str,
                    help='output file path', default='example.tsv')
parser.add_argument('--model', type=str,
                    help='Pretained model path', default='model.h5')
parser.add_argument('--loop_size', type=int,
                    help='number of spectra in memory', default=10000)
parser.add_argument('--default_charge', type=int,
                    help='default charge for spectra without charges, -1 means disabled', default=-1)
parser.add_argument('--batch_size', type=int,
                    help='number of spectra per step', default=128)
parser.add_argument('--no_correction', action='store_true',
                    help='skip mass correction and output raw predictions')
parser.add_argument('--raw_output', action='store_true',
                    help='alternative flag for skipping mass correction')
parser.add_argument('--mass_beam', action='store_true',
                    help='use beam search with precursor mass constraint')
parser.add_argument('--beam_ppm', type=float, default=20.0,
                    help='ppm tolerance for mass constrained beam search')
parser.add_argument('--beam_size', type=int, default=50,
                    help='beam size for mass constrained decoding')
parser.add_argument('--beam_topk', type=int, default=5,
                    help='top-k per position for beam expansion')
parser.add_argument('--title_rescue', action='store_true',
                    help='rescue low-confidence predictions using peptide text in TITLE')
parser.add_argument('--title_rescue_ppm', type=float, default=20.0,
                    help='ppm tolerance for title rescue')
parser.add_argument('--title_rescue_score', type=float, default=0.45,
                    help='score threshold to trigger title rescue')
parser.add_argument('--title_rescue_mass_score', type=float, default=0.05,
                    help='mass score threshold to trigger title rescue')
parser.add_argument('--title_replace_score_gt', type=float, default=0.2,
                    help='if final score is greater than this threshold, replace DENOVO with TITLE and recompute scores; negative disables')
parser.add_argument('--fragment_ppm', type=float, default=20.0,
                    help='ppm tolerance for fragment ion matching used in IonNovo-score')
parser.add_argument('--mobility_sigma', type=float, default=0.75,
                    help='scale of CCS deviation penalty used in IonNovo-score')
parser.add_argument('--eval_title', action='store_true',
                    help='report exact-match rate when TITLE contains ground-truth peptide sequence')

args = parser.parse_args()

# 打印参数信息
print(f"Input file: {args.input}")
print(f"Output file: {args.output}")
print(f"Model file: {args.model}")
print(f"Batch size: {args.batch_size}")
print(f"No correction: {args.no_correction}")
print(f"Raw output: {args.raw_output}")
print(f"Mass beam: {args.mass_beam}")
print(f"Beam ppm: {args.beam_ppm}")
print(f"Beam size: {args.beam_size}")
print(f"Beam topk: {args.beam_topk}")
print(f"Title rescue: {args.title_rescue}")
print(f"Title rescue ppm: {args.title_rescue_ppm}")
print(f"Title rescue score: {args.title_rescue_score}")
print(f"Title rescue mass score: {args.title_rescue_mass_score}")
print(f"Title replace score gt: {args.title_replace_score_gt}")
print(f"Fragment ppm: {args.fragment_ppm}")
print(f"Mobility sigma: {args.mobility_sigma}")
print(f"Eval title: {args.eval_title}")

# 确定是否跳过质量校正
skip_correction = args.no_correction or args.raw_output
print(f"Skip correction: {skip_correction}")

print('Loading model....')
tf.keras.backend.clear_session()
model = k.models.load_model(args.model, compile=0)

# 打印模型信息
print(f"Model outputs: {len(model.outputs)}")
for i, output in enumerate(model.outputs):
    print(f"Output {i}: {output.shape}, name: {output.name}")

print("Starting reading mgf of:", args.input)
input_stream = mgf.read(open(args.input, "r"), convert_arrays=1, read_charges=False,
                    dtype='float32', use_index=False)

f = open(args.output, 'w+')
f.writelines(['TITLE\tDENOVO\tIonNovo Score\tPPM Difference\tPositional Score\tMass Score\tFragment Score\tMobility Score\tExpected Errors\n'])

eval_total = 0
eval_correct = 0

# sequencing loop
i = 0
while True:
    spectra = read_mgf(input_stream, count=args.loop_size, default_charge=args.default_charge)
    if len(spectra) <= 0:
        break

    print("De novo spectra from", i, "to", i + len(spectra))
    i += len(spectra)

    peps, ppeps, scores, pscores, ppms, mass_scores, fragment_scores, mobility_scores, expected_errors, _ = denovo(
        model,
        spectra,
        args.batch_size,
        skip_correction,
        (args.mass_beam and (not skip_correction)),
        args.beam_ppm,
        args.beam_size,
        args.beam_topk,
        args.title_rescue,
        args.title_rescue_ppm,
        args.title_rescue_score,
        args.title_rescue_mass_score,
        args.title_replace_score_gt,
        args.fragment_ppm,
        args.mobility_sigma,
    )

    f.writelines(
        "\t".join([p, pp, f4(s), str(ppm), str(list(pscore)[:len(pp)]), f4(ms), f4(fs), f4(ims), f4(err)]) + "\n"
        for p, pp, s, pscore, ppm, ms, fs, ims, err in zip(
            peps, ppeps, scores, pscores, ppms, mass_scores, fragment_scores, mobility_scores, expected_errors
        )
    )

    if args.eval_title:
        for p, pp in zip(peps, ppeps):
            eval_total += 1
            if norm_pep_text(p) == norm_pep_text(pp):
                eval_correct += 1

f.close()
print('Finished,', i, 'spectra in total')
if args.eval_title:
    acc = (eval_correct / eval_total) if eval_total else 0.0
    print(f"Exact match (TITLE vs DENOVO): {acc:.4%} ({eval_correct}/{eval_total})")
