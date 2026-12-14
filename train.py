#!/usr/bin/env python

import os
import json
import numpy as np
import argparse
import sys

# ABLATION Configuration
parser = argparse.ArgumentParser(description='PepNet Training with Ablation Studies')
parser.add_argument('--dynamic_weight', type=int, default=1, help='Use Dynamic Weight Scheduler (1=Yes, 0=No)')
parser.add_argument('--ema_eval', type=int, default=1, help='Use EMA for Eval (1=Yes, 0=No)')
parser.add_argument('--norm', type=str, default='bn', choices=['bn', 'ln', 'none'], help='Normalization type')
parser.add_argument('--tcn', type=int, default=1, help='Use TCN (1=Yes, 0=No)')
parser.add_argument('--bottomup', type=int, default=1, help='Use Bottom-up fusion (1=Yes, 0=No)')

args, unknown = parser.parse_known_args()

ABLATION = {
    "use_dynamic_weight": args.dynamic_weight,
    "use_ema_eval": args.ema_eval,
    "norm": args.norm,
    "use_tcn": args.tcn,
    "use_bottomup": args.bottomup,
}

print(f"ABLATION Config: {ABLATION}")

import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

import random
import math
from dataclasses import dataclass, asdict

import pyteomics
from pyteomics import mgf, mass

import tensorflow as tf
import tensorflow.keras as keras
import tensorflow.keras as k
from tensorflow.keras import backend as K

from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau, LearningRateScheduler
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Dense, Add, Flatten, Activation, BatchNormalization
from tensorflow.keras.layers import LayerNormalization
from tensorflow.keras import Model, Input
from tensorflow.keras.losses import categorical_crossentropy, binary_crossentropy, MSE

def asnp(x): return np.asarray(x)
def asnp32(x): return np.asarray(x, dtype='float32')

def np32(x): return np.array(x, dtype='float32')

class config(dict):
    def __init__(self, *args, **kwargs):
        super(config, self).__init__(*args, **kwargs)
        self.__dict__ = self

class data_seq(k.utils.Sequence):
    def __init__(self, sps, processor, batch_size, shuffle=1, xonly=1, **kws):
        self.sps = sps
        self.processor = processor
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.xonly = xonly
        self.kws = kws

    def on_epoch_begin(self, ep):
        if ep > 0 and self.shuffle:

            np.random.seed(42 + ep)
            np.random.shuffle(self.sps)

    def __len__(self):
        return math.ceil(len(self.sps) / self.batch_size)

    def __getitem__(self, idx):
        start_idx = idx * self.batch_size
        end_idx = min(start_idx + self.batch_size, len(self.sps))

        if self.xonly:
            return (self.processor(self.sps[start_idx: end_idx], **self.kws), )
        else:
            return self.processor(self.sps[start_idx: end_idx], **self.kws)

def fastmass(pep, ion_type, charge, nmod=None, mod=None, cam=True):
    base = mass.fast_mass(pep, ion_type=ion_type, charge=charge)

    if cam: base += 57.021 * pep.count('C') / charge

    return base

def ppm(m1, m2):
    return ((m1 - m2) / m1) * 1000000

def ppmdiff(sp, pep=None):
    if pep is None: pep = sp['pep']
    mass = fastmass(pep, 'M', sp['charge'], mod=sp['mod'], nmod=sp['nmod'])
    return ((sp['mass'] - mass) / mass) * 1000000

def normalize_simple(x):
    x = np.array(x, dtype=np.float32)
    return x / (x.max() + 1e-8)

def normalize(it, mode):

    if mode == 0:
        return it

    elif mode == 2: return np.sqrt(it)

    elif mode == 3: return np.sqrt(np.sqrt(it))

    elif mode == 4: return np.sqrt(np.sqrt(np.sqrt(it)))

    return it

def remove_precursor(v, pre_mz, c, precision, low, r):

    for delta in (0, 1, 2):
        mz = pre_mz + delta / c
        if mz > 0 and mz >= low:
            pc = round((mz - low) / precision)

            if pc - r < len(v): v[max(0, pc - r): min(len(v), pc + r)] = 0
    return None


def flat(v, mz, it, pre, low, use_max):

    for i, x in enumerate(mz):
        pos = int(round((x - low) / pre))

        if pos < 0 or pos >= len(v): continue

        if use_max:
            v[pos] = max(v[pos], it[i])
        else:
            v[pos] += it[i]

    return v

def native_vectorlize(mz, it, mass, c, precision, dim, low, mode, v, kth, th, de, dn, use_max):
    it /= np.max(it)
    if dn > 0: it[it < dn] = 0
    it = normalize(it, mode)
    flat(v, mz, it, precision, low, use_max)
    if de == 1: remove_precursor(v, mass, c, precision, low, r=1)
    v /= np.max(v)
    return v

def vectorlize(mz, it, mass, c, precision, dim, low, mode, out=None, kth=-1, th=-1, de=1, dn=-1, use_max=0):
    if out is None: out = np.zeros(dim, dtype='float32')
    return native_vectorlize(asnp32(mz), np32(it), mass, c, precision, dim, low, mode, out, kth, th, de, dn, use_max)

mono = {"G": 57.021464, "A": 71.037114, "S": 87.032029, "P": 97.052764, "V": 99.068414, "T": 101.04768,
        "C": 161.01373, "L": 113.08406, "I": 113.08406, "D": 115.02694, "Q": 128.05858, "K": 128.09496,
        "E": 129.04259, "M": 131.04048, "m": 147.0354, "H": 137.05891, "F": 147.06441, "R": 156.10111,
        "Y": 163.06333, "N": 114.04293, "W": 186.07931, "O": 147.03538, "Z": 147.0354,
       }
mono = {k: v for k, v in sorted(mono.items(), key=lambda item: item[1])}

Alist = list('ACDEFGHIKLMNPQRSTVWYZ')
clist = ['*'] + Alist + [']', '[']
oh_dim = len(clist)

charMap = {aa: i for i, aa in enumerate(clist)}
mlist = asnp32([0] + [mono[a] for a in Alist] + [0, 0])

def AA_pairs_native(seq, v):
    for i in range(len(seq) - 1):
        v[(seq[i] - 1) * 20 + seq[i + 1] - 1] = 1
    return v

def AA_pairs(seq, out=None):
    if out is None: out = np.zeros(400, dtype='float32')

    return AA_pairs_native(seq, out)

def n_encode(seq, length, em):

    for i, aa in enumerate(seq):
        em[i][aa] = 1

    em[len(seq)][-1] = 1

    em[len(seq) + 1:, 0] = 1
    return em

def encode(seq, length=-1, out=None):
    if length <= 0: length = len(seq)

    out = np.zeros((length, oh_dim), dtype='float32') if out is None else out

    return n_encode(seq, length, out)

def toseq(pep):
    pep = pep.strip().upper()
    return np.int32([charMap[c] for c in pep])

valid_aa = set("ACDEFGHIKLMNPQRSTVWYZ")

def spectra_ok(sp, pmp_threshold=10):
    pep = sp.get('pep', '').strip().upper()
    charge = sp.get('charge', 0)
    mass = sp.get('mass', 0)

    if not pep:
        return False

    if any(c not in valid_aa for c in pep):
        return False

    if len(pep) > 32:
        return False

    if charge < 1 or charge > 4:
        return False

    try:
        if pmp_threshold > 0 and abs(ppmdiff(sp)) > pmp_threshold:
            return False
    except:

        return False

    return True

def filter_spectra(db):
    max_len = hyper.outlen
    return [sp for sp in db if spectra_ok(sp) and len(sp['pep']) < max_len]

cr = {1: 1, 2: 0.9, 3: 0.85, 4: 0.8, 5: 0.75, 6: 0.75, 7: 0.75, 8: 0.75}

def convert_mgf(sps):
    db = []

    for i, sp in enumerate(sps):
        param = sp['params']

        if not 'charge' in param:
            continue

        c = int(str(param['charge'][0])[0])

        pep = title = param['title']
        if 'seq' in param: pep = param['seq']

        if 'pepmass' in param: mass = param['pepmass'][0]
        else: mass = float(param['parent'])

        rtime = 0 if not 'RTINSECONDS' in param else float(param['RTINSECONDS'])

        if 'hcd' in param:
            try:
                hcd = param['hcd']
                if hcd[-1] == '%':
                    hcd = float(hcd)
                elif hcd[-2:] == 'eV':
                    hcd = float(hcd[:-2])
                    hcd = hcd * 500 * cr[c] / mass
                else:
                    raise Exception("Invalid type!")
            except:
                hcd = 0
        else: hcd = 0

        ion_mobility = 0.0
        ccs = 0.0

        if 'ION_MOBILITY' in param:
            try:
                ion_mob_str = str(param['ION_MOBILITY'])
                parts = ion_mob_str.split()
                if len(parts) >= 3:

                    raw_k0 = float(parts[-1])

                    if raw_k0 > 0:

                        ion_mobility_value = 1.0 / raw_k0

                        ion_mobility = (ion_mobility_value - 1.2) / 0.4
                        ion_mobility = np.clip(ion_mobility, -3.0, 3.0)

                        T = 320.0
                        M = 28.0
                        z = float(c)
                        m = mass

                        reduced_mass_term = np.sqrt(T * (M * m) / (M + m))

                        ccs = 18500.0 * z * ion_mobility_value * reduced_mass_term

                        ccs_normalized = (ccs - 200.0) / 100.0
                        ccs_normalized = np.clip(ccs_normalized, -3.0, 3.0)
                        ccs = ccs_normalized
                    else:
                        ion_mobility = 0.0
                        ccs = 0.0
                else:

                    try:
                        raw_k0 = float(ion_mob_str)
                        if raw_k0 > 0:

                            ion_mobility_value = 1.0 / raw_k0
                            ion_mobility = (ion_mobility_value - 1.2) / 0.4
                            ion_mobility = np.clip(ion_mobility, -3.0, 3.0)

                            T = 320.0
                            M = 28.0
                            z = float(c)
                            m = mass
                            reduced_mass_term = np.sqrt(T * (M * m) / (M + m))
                            ccs = 18500.0 * z * ion_mobility_value * reduced_mass_term
                            ccs_normalized = (ccs - 200.0) / 100.0
                            ccs_normalized = np.clip(ccs_normalized, -3.0, 3.0)
                            ccs = ccs_normalized
                        else:
                            ion_mobility = 0.0
                            ccs = 0.0
                    except:
                        ion_mobility = 0.0
                        ccs = 0.0
            except Exception:
                ion_mobility = 0.0
                ccs = 0.0

        mz = sp['m/z array']
        it = sp['intensity array']

        db.append({'pep': pep, 'charge':c, 'mass': mass, 'mz': mz, 'it': it, 'nmod': 0,
                   'mod': np.zeros(len(pep), 'int32'),
                   'nce': hcd, 'title': title, 'ion_mobility': ion_mobility, 'ccs': ccs })

    return db

types = {'un': 0, 'cid': 1, 'etd': 2, 'hcd': 3, 'ethcd': 4, 'etcid': 5}

def readmgf(fn, type):
    file = open(fn, "r")
    data = mgf.read(file, convert_arrays=1, read_charges=False, dtype='float32', use_index=False)

    codes = convert_mgf(data)

    for sp in codes:
        sp['type'] = types[type]
    return codes

def i2l(sps):
    sps = [sp.copy() for sp in sps]
    for sp in sps:
        sp['pep'] = sp['pep'].replace('I', 'L')
    return sps

def norm_layer(norm):
    def get_norm_layer(**kws):
        if norm == 'bn':
            return BatchNormalization(**kws)
        elif norm == 'bn0':
            return BatchNormalization(gamma_initializer='zeros', **kws)
        elif norm == 'in':
            return BatchNormalization(**kws)
        elif norm == 'ln':
            return LayerNormalization(**kws)
        elif norm is None or norm == 'none':
            return lambda x: x
        else:
            return BatchNormalization(**kws)
    return get_norm_layer

def layerset(c2d=0, norm=None, ghost=0):
    if c2d:
        return config({
            'ConvLayer': k.layers.Conv2D,
            'UpSamplingLayer': k.layers.UpSampling2D,
            'MaxPoolingLayer': k.layers.MaxPooling2D,
            'AveragePoolingLayer': k.layers.AveragePooling2D,
            'GlobalPoolingLayer': k.layers.GlobalAveragePooling2D,
            'GlobalMaxLayer': k.layers.GlobalMaxPooling2D,
            'ZeroPadding': k.layers.ZeroPadding2D,
            'c2d': c2d,
            'normalizer': norm_layer(norm)
        })

    return config({
        'ConvLayer': k.layers.Conv1D,
        'UpSamplingLayer': k.layers.UpSampling1D,
        'MaxPoolingLayer': k.layers.MaxPooling1D,
        'AveragePoolingLayer': k.layers.AveragePooling1D,
        'GlobalPoolingLayer': k.layers.GlobalAveragePooling1D,
        'GlobalMaxLayer': k.layers.GlobalMaxPooling1D,
        'ZeroPadding': k.layers.ZeroPadding1D,
        'c2d': c2d,
        'normalizer': norm_layer(norm)
    })

def merge(o1, c1, c2d=0, strides=1, lset={}, norm=None, mact=None):
    lset = layerset(c2d, norm, **lset)

    layers = K.int_shape(c1)[-1]

    if strides > 1 or K.int_shape(o1)[-1] != layers:
        if strides > 1:
            o1 = lset.ZeroPadding((0, strides-1))(o1)
            o1 = lset.AveragePoolingLayer(strides)(o1)

        if K.int_shape(o1)[-1] != layers:
            o1 = lset.ConvLayer(layers, kernel_size=1, padding='same')(o1)

        o1 = lset.normalizer()(o1)

    if mact is None:
        return Add()([o1, c1])
    else:
        return Activation(mact)(Add()([o1, c1]))

def conv(x, layers, kernel, c2d=0, act='elu', lset={}, norm=None, dilation_rate=1,
        tcn=1, strides=1, se=0, **kws):
    lset = layerset(c2d, norm, **lset)

    if isinstance(kernel, int): kernel = (kernel,)
    for i, ks in enumerate(kernel):
        if i > 0: x = Activation(act)(x)

        x = lset.ConvLayer(layers, kernel_size=ks, padding='same',
                          strides=strides, dilation_rate=dilation_rate,
                          kernel_regularizer=tf.keras.regularizers.l2(2e-4),
                          bias_regularizer=tf.keras.regularizers.l2(1e-4), **kws)(x)
        x = lset.normalizer()(x)

        for r in range(1, tcn):
            assert strides == 1 and dilation_rate == 1

            x = Activation(act)(x)
            x = lset.ConvLayer(layers, kernel_size=kernel,
                           padding='same', dilation_rate=2**r,
                           kernel_regularizer=tf.keras.regularizers.l2(1e-4), **kws)(x)
            x = lset.normalizer()(x)

    return x

def res(x, l, ks, add=1, act='relu', c2d=False, norm=None, pool=2, strides=1,
        pooling='nil', lset={}, **kws):
    if not c2d: assert K.ndim(x) == 3
    else: assert K.ndim(x) == 4

    if pooling == 'up': x = lset.UpSamplingLayer(pool)(x)

    xc = conv(x, l, ks, c2d=c2d, lset=lset, norm=norm, act=act, strides=strides, **kws)

    if add: xc = merge(x, xc, c2d=c2d, lset=lset, norm=norm, mact=None, strides=strides)

    x = Activation(act)(xc)

    if pooling == 1 or pooling == 'max': x = lset.MaxPoolingLayer(pool)(x)
    elif pooling == 2 or pooling == 'ave': x = lset.AvePoolingLayer(pool)(x)

    return x

class DynamicWeightScheduler(tf.keras.callbacks.Callback):
    def __init__(self, initial_weights, target_weights, total_epochs):
        super().__init__()
        self.initial_weights = initial_weights
        self.target_weights = target_weights
        self.total_epochs = total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        progress = min(epoch / self.total_epochs, 1.0)
        current_weights = {}
        for task in self.initial_weights:
            initial = self.initial_weights[task]
            target = self.target_weights[task]
            current_weights[task] = initial + (target - initial) * progress
        if hasattr(self.model, 'loss_weights'):
            for task, weight in current_weights.items():
                if task in self.model.loss_weights:
                    self.model.loss_weights[task] = weight

class CosineAnnealingScheduler(tf.keras.callbacks.Callback):
    def __init__(self, initial_lr, min_lr, total_epochs, restart_epochs=None):
        super().__init__()
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.total_epochs = total_epochs
        self.restart_epochs = restart_epochs or total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        cycle_epoch = epoch % self.restart_epochs
        cosine_decay = 0.5 * (1 + np.cos(np.pi * cycle_epoch / self.restart_epochs))
        lr = self.min_lr + (self.initial_lr - self.min_lr) * cosine_decay
        K.set_value(self.model.optimizer.learning_rate, lr)

class LRSchedulerLogger(tf.keras.callbacks.Callback):
    """Record the current optimizer LR into logs so History.history['lr'] is populated."""
    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        try:
            lr = float(K.get_value(self.model.optimizer.learning_rate))
        except Exception:
            try:
                lr = float(K.get_value(self.model.optimizer.lr))
            except Exception:
                lr = None
        if lr is not None:
            logs['lr'] = lr

class EMAEval(tf.keras.callbacks.Callback):
    def __init__(self, model, decay=0.999):
        super().__init__()
        self.shadow = [w.numpy() for w in model.weights]
        self.decay = decay
        self.backup = None

    def on_train_batch_end(self, batch, logs=None):
        for s, w in zip(self.shadow, self.model.weights):
            s *= self.decay
            s += (1 - self.decay) * w.numpy()

    def on_test_begin(self, logs=None):
        self.backup = [w.numpy() for w in self.model.weights]
        for w, s in zip(self.model.weights, self.shadow):
            w.assign(s)

    def on_test_end(self, logs=None):
        for w, b in zip(self.model.weights, self.backup):
            w.assign(b)

class hyper_para():
    @dataclass(frozen = True)
    class hyper():
        lmax: int = 30
        outlen: int = lmax + 2
        m1max: int = -1
        mz_max: int = 2048
        pre: float = 0.1
        low: float = 0
        dim: int = int(mz_max / pre)
        sp_dim: int = 4
        maxc: int = 8

        mode: int = 3
        kth: int = 50

        dynamic = config({'enhance': 0, 'bsz': 512, 'eps': 100, 'initial_lr': 1e-3})

        inputs = config({
            'y': ([sp_dim, dim], 'float32'),
            'info': ([3], 'float32'),
            'charge': ([maxc], 'float32')
        })

    def __init__(self):
        self.inner = self.__class__.hyper()

    def __getattr__(self, att):
        return getattr(self.inner, att)

    def dict(self):
        return asdict(self.inner)

class data_processor():
    def __init__(self, hyper):
        self.hyper = hyper

    def data_enhance(self, mzs, its, noise_factor=0.01, augment_prob=0.1):
        its = normalize_simple(its)

        if np.random.rand() < augment_prob:
            noise = np.random.normal(0, noise_factor, its.shape)
            its = its + noise
            its = np.clip(its, 0, None)

        if np.random.rand() < augment_prob * 0.5:
            scale_factor = np.random.uniform(0.8, 1.2)
            its = its * scale_factor

        if np.random.rand() < augment_prob * 0.3:
            dropout_mask = np.random.rand(*its.shape) > 0.05
            its = its * dropout_mask

        its = normalize_simple(its)
        return mzs, its

    def get_inputs(self, sps, training=1):
        hyper = self.hyper
        batch_size = len(sps)

        inputs = config({})
        for spec in hyper.inputs:
            inputs[spec] = np.zeros((batch_size, *hyper.inputs[spec][0]), dtype=hyper.inputs[spec][1])

        for i, sp in enumerate(sps):
            mass, c, mzs, its = sp['mass'], sp['charge'], sp['mz'], sp['it']
            mzs = mzs / 1.00052

            if training and hyper.dynamic.enhance:
                mzs, its = self.data_enhance(mzs, its)
            else:
                its = normalize(its, self.hyper.mode)

            inputs.info[i][0] = mass / hyper.mz_max
            inputs.info[i][1] = sp['type']

            inputs.info[i][2] = sp.get('nce', 0) if 'nce' in sp else sp.get('hcd', 0) / 100.0
            inputs.charge[i][c - 1] = 1

            precursor_index = min(hyper.dim - 1, round((mass * c - c + 1) / hyper.pre))
            vectorlize(mzs, its, mass, c, hyper.pre, hyper.dim, hyper.low, 0, out=inputs.y[i][0], use_max=1)
            inputs.y[i][1][:precursor_index] = inputs.y[i][0][:precursor_index][::-1]

            vectorlize(mzs, its, mass, c, hyper.pre, hyper.dim, hyper.low, 0, out=inputs.y[i][2], use_max=0)
            inputs.y[i][3][:precursor_index] = inputs.y[i][2][:precursor_index][::-1]

        return tuple([inputs[key] for key in inputs])

    def process(self, sps, training=1, simple_mode=False):
        hyper = self.hyper

        batch_size = len(sps)

        rst = config({
            'peps': np.zeros((batch_size, hyper.outlen, oh_dim), dtype='float32')
        })

        if not simple_mode:
            mtl = config({
                'exist': ([len(Alist)], 'float32'),
                'ccs': ([1], 'float32'),
                'di': ([400], 'float32'),
                'length': ([hyper.outlen], 'float32'),
                'rk': ([1], 'float32'),
                'charge': ([hyper.maxc], 'float32'),
                'mass': ([1], 'float32')
            })

            for task in mtl:
                rst[task] = np.zeros((batch_size, *mtl[task][0]), dtype=mtl[task][1])

        for i, sp in enumerate(sps):
            pep, mass, c, mzs, its = sp['pep'], sp['mass'], sp['charge'], sp['mz'], sp['it']
            pep = sp['pep'].upper().replace('I', 'L')

            if training and False and np.random.rand() < 0.005:
                pep_list = list(pep)
                if len(pep_list) > 0:

                    noise_pos = np.random.randint(0, len(pep_list))

                    noise_aa = np.random.choice(Alist)
                    pep_list[noise_pos] = noise_aa
                    pep = ''.join(pep_list)

            seq = toseq(pep)
            encode(seq, out=rst.peps[i])

            if not simple_mode:

                rst.mass[i] = mass / 4000
                rst.charge[i][c - 1] = 1
                rst.length[i][len(pep)] = 1
                rst.rk[i] = int(pep[-1] == 'R' or pep[-1] == 'K')

                AA_pairs(seq, out=rst.di[i])

                if 'ccs' in sp:
                    ccs_value = sp['ccs']

                    rst.ccs[i] = np.clip(ccs_value, -3.0, 3.0)
                elif 'ion_mobility' in sp:

                    raw_mobility = sp['ion_mobility']
                    if raw_mobility != 0.0:

                        ion_mobility_value = raw_mobility * 0.4 + 1.2
                        K0 = 1.0 / ion_mobility_value
                        T = 320.0
                        M = 28.0
                        z = float(c)
                        m = mass
                        reduced_mass_term = np.sqrt(T * (M * m) / (M + m))
                        ccs = 18500.0 * z * ion_mobility_value * reduced_mass_term
                        ccs_normalized = (ccs - 200.0) / 100.0
                        rst.ccs[i] = np.clip(ccs_normalized, -3.0, 3.0)
                    else:
                        rst.ccs[i] = 0.0
                else:
                    rst.ccs[i] = 0.0

                for c in pep:
                    rst.exist[i][charMap[c] - 1] = 1

        inputs = self.get_inputs(sps, training=training)

        return (inputs, {key: rst[key] for key in rst})

hyper = hyper_para()
processor = data_processor(hyper)

def bottomup(fu, norm='in', act='relu', **kws):
    v1 = fu[0]
    fu = fu[1:]

    for u in fu:
        v1 = res(v1, K.int_shape(u)[-1], 5, act=act, strides=2, norm=norm, add=0, **kws)
        v1 = k.layers.Add()([v1, u])

    return v1

class denovo_model():
    @staticmethod
    def sp_net(hyper, act='silu', norm='in', use_tcn=1, use_bottomup=1):
        inp = Input(shape=hyper.inputs['y'][0], name='sub_sp_inp')
        mz_inp = Input(shape=hyper.inputs['info'][0], name='sub_mz_inp')
        c_inp = Input(shape=hyper.inputs['charge'][0], name='sub_charge_inp')

        v1 = k.layers.Permute((2, 1))(inp)

        def sub_net(v1, act='relu'):
            for i, l in enumerate([8, 12]):
                v1 = res(v1, l, 7, norm=norm, add=1, act=act, strides=2)

            lst = []

            fils = np.int32([16, 24, 32, 48, 64]) * 8
            tcn = np.int32([8, 7, 6, 5, 4, ]) + 1

            for i, (l, r) in enumerate(zip(fils, tcn)):
                if i > 0:
                    v1 = res(v1, l, 9, norm=norm, add=1, act=act, strides=2)

                ext = r - 5
                if r > ext:
                    r = r - ext
                    ks = int(5 * 2 ** ext) - 1
                else:
                    ks = int(5 * 2 ** int(r - 1)) - 1
                    r = 1

                if use_tcn == 0:
                    r = 1

                v1 = res(v1, l, ks, tcn=r, norm=norm, add=1, act=act)

                lst.append(v1)
            return v1, lst

        v1, lst = sub_net(v1)
        
        if use_bottomup:
            v1 = bottomup(lst[2:])


        v1 = k.layers.Permute((2, 1))(v1)
        v1 = res(v1, hyper.outlen, 1, act=act, norm=norm, add=0)
        v1 = k.layers.Permute((2, 1))(v1)

        l_size = K.int_shape(v1)[-2]
        infos = k.layers.Concatenate(axis=-1)([mz_inp, c_inp])
        infos = k.layers.Reshape((l_size, 1))(k.layers.Dense(l_size, activation='sigmoid')(infos))
        v1 = k.layers.Concatenate(axis=-1)([v1, infos])

        return k.models.Model([inp, mz_inp, c_inp, ], v1, name='sp_net')

    @staticmethod
    def auxiliary_tasks(v1, hyper, act='silu', norm='in'):
        def vec_dense(x, nodes, name, act='sigmoid', layers=tuple(), **kws):
            for l in layers: x = res(x, l, 3, act='relu', **kws)
            x = k.layers.GlobalAveragePooling1D()(x)

            x = k.layers.Dense(nodes, activation=act, name=name, dtype='float32')(x)
            return x

        aux_outputs = []

        shared_base = k.layers.GlobalAveragePooling1D()(v1)
        shared_embedding = k.layers.Dense(256, activation='silu',
                                         kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                                         bias_regularizer=tf.keras.regularizers.l2(1e-5),
                                         kernel_initializer='he_normal',
                                         bias_initializer='zeros')(shared_base)
        shared_embedding = k.layers.BatchNormalization()(shared_embedding)
        shared_embedding = k.layers.Dropout(0.15)(shared_embedding)

        mass_branch = k.layers.Dense(1, activation='linear', name='mass', dtype='float32',
                                    kernel_initializer='glorot_uniform',
                                    bias_initializer='zeros')(shared_embedding)
        aux_outputs.append(mass_branch)

        aux_outputs.append(vec_dense(v1, hyper.outlen, act='softmax', normal=norm, name='length'))
        aux_outputs.append(vec_dense(v1, 1, normal=norm, name='rk'))

        charge_branch = k.layers.Dense(hyper.maxc, activation='softmax', name='charge', dtype='float32',
                                      kernel_initializer='glorot_uniform',
                                      bias_initializer='zeros')(shared_embedding)
        aux_outputs.append(charge_branch)

        x = v1
        x = k.layers.GlobalAveragePooling1D()(x)
        x = k.layers.Dense(len(Alist), kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                          bias_regularizer=tf.keras.regularizers.l2(1e-5))(x)
        x = k.layers.Dropout(0.35)(x)
        x = Activation('sigmoid', name='exist', dtype='float32')(x)
        aux_outputs.append(x)

        x = shared_base

        x = k.layers.Dense(256, activation='silu',
                          kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                          bias_regularizer=tf.keras.regularizers.l2(1e-5),
                          kernel_initializer='he_normal',
                          bias_initializer='zeros')(x)
        x = k.layers.BatchNormalization()(x)
        x = k.layers.Dropout(0.1)(x)

        x = k.layers.Dense(128, activation='silu',
                          kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                          bias_regularizer=tf.keras.regularizers.l2(1e-5),
                          kernel_initializer='he_normal',
                          bias_initializer='zeros')(x)
        x = k.layers.BatchNormalization()(x)
        x = k.layers.Dropout(0.1)(x)

        x = k.layers.Dense(64, activation='silu',
                          kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                          bias_regularizer=tf.keras.regularizers.l2(1e-5),
                          kernel_initializer='he_normal',
                          bias_initializer='zeros')(x)

        x = k.layers.Dense(1, activation='linear', name='ccs', dtype='float32',
                          kernel_initializer='glorot_uniform',
                          bias_initializer='zeros')(x)
        aux_outputs.append(x)

        x = v1
        x = k.layers.GlobalAveragePooling1D()(x)
        x = k.layers.Dense(400, kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                          bias_regularizer=tf.keras.regularizers.l2(1e-5))(x)
        x = k.layers.Dropout(0.35)(x)
        x = k.layers.Activation('sigmoid', name='di', dtype='float32')(x)
        aux_outputs.append(x)

        return aux_outputs

    @staticmethod
    def build_simple(hyper, act='relu', norm='bn', use_tcn=1, use_bottomup=1):
        inp = Input(shape=hyper.inputs['y'][0], name='sp_inp')
        mz_inp = Input(shape=hyper.inputs['info'][0], name='mz_inp')
        c_inp = Input(shape=hyper.inputs['charge'][0], name='charge_inp')
        model_inputs = [inp, mz_inp, c_inp]

        spmodel = denovo_model.sp_net(hyper, norm=norm, use_tcn=use_tcn, use_bottomup=use_bottomup)
        sp_vector = spmodel(model_inputs)

        x = sp_vector

        x = k.layers.Conv1D(oh_dim, kernel_size=1, padding='same')(x)

        peps_out = k.layers.Activation('softmax', name='peps')(x)

        model = k.models.Model(inputs=model_inputs, outputs=peps_out)

        return model, model, spmodel

    @staticmethod
    def build(hyper, act='silu', norm='in', use_tcn=1, use_bottomup=1):
        inp = Input(shape=hyper.inputs['y'][0], name='sp_inp')
        mz_inp = Input(shape=hyper.inputs['info'][0], name='mz_inp')
        c_inp = Input(shape=hyper.inputs['charge'][0], name='charge_inp')
        model_inputs = [inp, mz_inp, c_inp]

        spmodel = denovo_model.sp_net(hyper, norm=norm, use_tcn=use_tcn, use_bottomup=use_bottomup)
        sp_vector = spmodel(model_inputs)

        aux_outputs = denovo_model.auxiliary_tasks(sp_vector, hyper, norm=norm)

        shared_base = k.layers.GlobalAveragePooling1D()(sp_vector)
        shared_embedding = k.layers.Dense(256, activation='silu',
                                         kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                                         bias_regularizer=tf.keras.regularizers.l2(1e-5),
                                         kernel_initializer='he_normal',
                                         bias_initializer='zeros')(shared_base)
        shared_embedding = k.layers.BatchNormalization()(shared_embedding)
        shared_embedding = k.layers.Dropout(0.1)(shared_embedding)

        l_size = K.int_shape(sp_vector)[-2]
        shared_expanded = k.layers.Reshape((l_size, 1))(k.layers.Dense(l_size, activation='silu')(shared_embedding))
        fusion = k.layers.Concatenate()([sp_vector, shared_expanded])
        fusion = k.layers.Dense(512, activation='silu',
                               kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                               bias_regularizer=tf.keras.regularizers.l2(1e-5))(fusion)

        fusion = k.layers.Dropout(0.1)(fusion)

        x = res(fusion, oh_dim * 2, 3, act=act, norm=norm, add=0)
        x = res(x, oh_dim, 3, act=act, norm=norm, add=0)

        final_pep = k.layers.Conv1D(oh_dim, kernel_size=1, padding='same', use_bias=1,
                                   kernel_regularizer=tf.keras.regularizers.l2(1e-4),
                                   bias_regularizer=tf.keras.regularizers.l2(1e-5))(x)
        final_pep = k.layers.Dropout(0.08)(final_pep)
        final_pep = k.layers.Activation('softmax', name='peps', dtype='float32')(final_pep)

        full_model = k.models.Model(inputs=model_inputs, outputs=aux_outputs + [final_pep], name='full_model')
        novo = k.models.Model(inputs=model_inputs, outputs=final_pep, name='denovo')

        return full_model, novo, spmodel

class model_builder():
    def __init__(self, hyper, denovo_model=denovo_model, simple_mode=False):
        self.hyper = hyper
        self.param = config()
        self.loss_fn = self.__class__.loss_fn
        self.denovo_model = denovo_model
        self.simple_mode = simple_mode

    class loss_fn:
        @staticmethod
        def mse_ce(fn=k.losses.categorical_crossentropy, c=0.25):

            def mse(yt, yp):
                yt = K.cast(yt, yp.dtype)

                ce = fn(yt, yp)
                yt = K.cast(K.argmax(yt, axis=-1), 'float32') / 32.0
                yp = K.cast(K.argmax(yp, axis=-1), 'float32') / 32.0
                return c * k.losses.mean_absolute_error(yt, yp) + ce * 0.25
            return mse

        @staticmethod
        def mass_ce(fn=k.losses.categorical_crossentropy, c=0.001):
            def mse(yt, yp):
                yt = K.cast(yt, yp.dtype)
                ce_loss = fn(yt, yp)

                mp = K.sum(K.batch_flatten(yp * mlist), axis=-1)
                mt = K.sum(K.batch_flatten(yt * mlist), axis=-1)

                return c * k.losses.mean_absolute_error(mp, mt) + ce_loss
            return mse

        @staticmethod
        def mask_ce(yt, yp, ls=0.00):
            yts = K.argmax(yt, axis=-1)
            mask = K.cast(K.greater(yts, 0), dtype='int32')

            loss = k.losses.categorical_crossentropy(yt, yp, label_smoothing=0.05)

            return K.sum(loss, axis=-1) / K.cast(K.sum(mask, axis=-1), dtype=K.floatx())

        @staticmethod
        def mask_acc(yt, yp):
            yts = K.argmax(yt, axis=-1)
            yps = K.argmax(yp, axis=-1)

            mask = K.cast(K.greater(yts, 0), dtype='float32')

            correct = K.cast(K.equal(yts, yps), dtype='float32')

            masked_correct = correct * mask

            sample_acc = K.sum(masked_correct, axis=-1) / (K.sum(mask, axis=-1) + K.epsilon())

            return K.mean(sample_acc)

        @staticmethod
        def full_acc(yt, yp):
            yts = K.argmax(yt, axis=-1)
            yps = K.argmax(yp, axis=-1)

            return K.cast(K.all(K.equal(yts, yps), axis=-1), dtype='float32')

    def set_loss_simple(self):
        self.losses = {
            "peps": lambda yt, yp: self.loss_fn.mask_ce(yt, yp, ls=0.05)
        }

        self.weights = {
            "peps": 1.0
        }

        self.metrics = {
            "peps": [self.loss_fn.mask_acc]
        }

    def set_loss(self):
        self.losses = {
            "peps": k.losses.CategoricalCrossentropy(label_smoothing=0.05),
            "exist": binary_crossentropy,
            "ccs": MSE,
            "di": binary_crossentropy,
            "mass": MSE,
            'rk': binary_crossentropy,
            "charge": categorical_crossentropy,
            'length': categorical_crossentropy
        }

        self.weights = {
            "peps": 1.0,
            "mass": 0.05,
            "charge": 0.03,
            "ccs": 0.02,
            "exist": 0.0,
            "di": 0.0, 'rk': 0.0, "length": 0.0
        }

        def precision_metric(y_true, y_pred):
            y_true_labels = K.argmax(y_true, axis=-1)
            y_pred_labels = K.argmax(y_pred, axis=-1)
            mask = K.cast(K.greater(y_true_labels, 0), dtype='float32')

            true_positives = K.sum(K.cast(K.equal(y_true_labels, y_pred_labels), dtype='float32') * mask)
            predicted_positives = K.sum(mask)

            precision = true_positives / (predicted_positives + K.epsilon())
            return precision

        def recall_metric(y_true, y_pred):
            y_true_labels = K.argmax(y_true, axis=-1)
            y_pred_labels = K.argmax(y_pred, axis=-1)
            mask = K.cast(K.greater(y_true_labels, 0), dtype='float32')

            true_positives = K.sum(K.cast(K.equal(y_true_labels, y_pred_labels), dtype='float32') * mask)
            actual_positives = K.sum(mask)

            recall = true_positives / (actual_positives + K.epsilon())
            return recall

        def f1_metric(y_true, y_pred):
            prec = precision_metric(y_true, y_pred)
            rec = recall_metric(y_true, y_pred)
            f1 = 2 * (prec * rec) / (prec + rec + K.epsilon())
            return f1

        self.metrics = {
            "peps": [self.loss_fn.mask_acc, precision_metric, recall_metric, f1_metric],
            "ccs": 'mae',
            "exist": 'binary_accuracy',
            'rk': 'acc',
            'di': 'binary_accuracy',
            'charge': 'acc'
        }

    def build(self, summary=True, **kws):
        if self.simple_mode:
            self.dm, self.novo, spmodel = self.denovo_model.build_simple(self.hyper, **kws)
            self.rest = [spmodel]
        else:
            self.dm, self.novo, *self.rest = self.denovo_model.build(self.hyper, **kws)
        if summary and len(self.rest) > 0:
            self.rest[0].summary()
        return self.dm, self.novo

    def compile(self, model=None, opt=None):
        if self.simple_mode:
            self.set_loss_simple()
            if opt is None:
                opt = k.optimizers.Adam(learning_rate=1e-3, clipnorm=5.0)
        else:
            self.set_loss()
            if opt is None:
                opt = 'adam'

        if model is None:
            self.dm.compile(optimizer=opt, loss=self.losses, loss_weights=self.weights, metrics=self.metrics, run_eagerly=False)
        else:
            model.compile(optimizer=opt, loss=self.losses, loss_weights=self.weights, metrics=self.metrics, run_eagerly=False)

random.seed(42)
np.random.seed(42)
tf.random.set_seed(42)

class StopAtThreshold(tf.keras.callbacks.Callback):
    def __init__(self, monitor='val_peps_mask_acc', threshold=0.6, mode='max', verbose=1):
        super(StopAtThreshold, self).__init__()
        self.monitor = monitor
        self.threshold = threshold
        self.mode = mode
        self.verbose = verbose

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        monitor_key = self.monitor
        # Fallback to find the correct key if the default one is missing
        if monitor_key not in logs:
             for key in logs.keys():
                 if 'val' in key and 'acc' in key and 'peps' in key:
                     monitor_key = key
                     break
             if monitor_key not in logs:
                  for key in logs.keys():
                      if 'val' in key and 'acc' in key:
                          monitor_key = key
                          break
        
        if monitor_key in logs:
            current = logs.get(monitor_key)
            if current is not None:
                if (self.mode == 'max' and current > self.threshold) or \
                   (self.mode == 'min' and current < self.threshold):
                    if self.verbose > 0:
                        print(f'\nEpoch {epoch+1}: early stopping threshold reached. '
                              f'{monitor_key} = {current:.4f} > {self.threshold}')
                    self.model.stop_training = True

class train_mgr():
    def __init__(self, simple_mode=False, use_ema_for_eval=True):
        self.simple_mode = simple_mode
        self.use_ema_for_eval = use_ema_for_eval

    def data_generator(self, sps, **kws):
        if self.simple_mode:
            def simple_processor(sps_batch, **proc_kws):
                return processor.process(sps_batch, simple_mode=True, **proc_kws)
            return data_seq(sps, simple_processor, hyper.dynamic.bsz, xonly=0, **kws)
        else:
            return data_seq(sps, processor.process, hyper.dynamic.bsz, xonly=0, **kws)

    def setup(self, **kws):
        self.his = tf.keras.callbacks.History()

        class EarlyStopWithWeightSave(tf.keras.callbacks.Callback):
            def __init__(self, train_mgr_instance):
                super().__init__()
                self.train_mgr = train_mgr_instance
                self.early_stopped = False

            def on_train_end(self, logs=None):
                if self.early_stopped:
                    try:
                        self.train_mgr.save_task_weights()
                    except Exception:
                        pass

            def on_epoch_end(self, epoch, logs=None):
                if hasattr(self.model, 'stop_training') and self.model.stop_training:
                    self.early_stopped = True

        self.early_stop_callback = EarlyStopWithWeightSave(self)

        initial_weights = {'peps': 1.0, 'mass': 0.00, 'charge': 0.00, 'ccs': 0.00}
        target_weights = {'peps': 1.0, 'mass': 0.05, 'charge': 0.03, 'ccs': 0.02}

        # NOTE:
        # We avoid creating/inserting a concrete cosine scheduler here to prevent duplicate
        # LR schedulers. A scheduler will be inserted later in `compile()` via
        # `create_lr_scheduler()`. Here we keep the core callbacks and add a logger
        # that ensures the learning rate is recorded into History.history['lr'].
        self.callbacks = [
            ModelCheckpoint('novo4.hdf5', save_best_only=True, monitor='val_loss', mode='min', verbose=1),
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                mode='min',
                patience=20,
                restore_best_weights=True,
                verbose=1,
                min_delta=0.001
            ),
            self.early_stop_callback,
            LRSchedulerLogger(),
            StopAtThreshold(threshold=0.75)
        ]

        if ABLATION["use_dynamic_weight"]:
            self.callbacks.insert(2, DynamicWeightScheduler(initial_weights, target_weights, hyper.dynamic.eps))

        self.builder = model_builder(hyper, simple_mode=self.simple_mode)
        self.dm, self.novo, *self.other_model = self.builder.build(**kws)

        if self.use_ema_for_eval:
            ema_callback = EMAEval(self.dm, decay=0.999)
            self.callbacks.append(ema_callback)
        return self.dm, self.novo

    def create_lr_scheduler(self):
        scheduler_type = getattr(hyper.dynamic, 'scheduler_type', 'cosine_decay')
        if scheduler_type == 'cosine_decay':
            return self.create_cosine_decay_scheduler()
        elif scheduler_type == 'exponential_decay':
            return self.create_exponential_decay_scheduler()
        elif scheduler_type == 'step_decay':
            return self.create_step_decay_scheduler()
        elif scheduler_type == 'adaptive':
            return self.create_adaptive_scheduler()
        else:
            return self.create_cosine_decay_scheduler()

    def create_cosine_decay_scheduler(self):
        lr_max = getattr(hyper.dynamic, 'initial_lr', 3e-5)
        lr_min = 1e-7
        T_0 = 20
        T_mult = 1.5

        T_0_state = [T_0]
        last_lr = [lr_max]

        def cosine_annealing_with_restart(epoch):
            import math

            warmup_epochs = 3
            if epoch < warmup_epochs:
                lr_start = 1e-6
                lr = lr_start + (lr_max - lr_start) * (epoch / warmup_epochs)
                last_lr[0] = lr
                return lr

            T_cur = (epoch - warmup_epochs) % T_0_state[0]
            progress = T_cur / T_0_state[0]

            lr = lr_min + (lr_max - lr_min) * (1 + math.cos(math.pi * progress)) / 2

            smoothing_factor = 0.9
            lr = smoothing_factor * last_lr[0] + (1 - smoothing_factor) * lr
            last_lr[0] = lr

            if (epoch - warmup_epochs) % T_0_state[0] == 0 and epoch > warmup_epochs:
                T_0_state[0] = int(T_0_state[0] * T_mult)

            return max(lr, lr_min)

        return LearningRateScheduler(cosine_annealing_with_restart, verbose=1)

    def create_exponential_decay_scheduler(self):
        initial_lr = hyper.dynamic.initial_lr
        decay_rate = 0.95

        def exponential_decay(epoch):
            return initial_lr * (decay_rate ** epoch)

        return LearningRateScheduler(exponential_decay, verbose=1)

    def create_step_decay_scheduler(self):
        initial_lr = hyper.dynamic.initial_lr
        def step_decay(epoch):
            decay_factor = 0.9 ** (epoch // 5)
            return initial_lr * decay_factor

        return LearningRateScheduler(step_decay, verbose=1)

    def create_adaptive_scheduler(self):
        return ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=6,
            min_lr=1e-7,
            verbose=1,
            mode='min'
        )

    def prepare_data(self):
        raw_train = readmgf('train.mgf', 'hcd')
        filtered_train = filter_spectra(raw_train)
        self.trainingset = i2l(filtered_train)
        raw_val = readmgf('validation.mgf', 'hcd')
        filtered_val = filter_spectra(raw_val)
        self.valset = i2l(filtered_val)
        self.enable_cv = False

    def compile(self, bsz=None, lr=None):
        if not self.simple_mode:
            try:
                tf.config.optimizer.set_jit(True)
            except Exception:
                pass
        if self.simple_mode:
            hyper.dynamic.eps = 30
        else:
            hyper.dynamic.eps = 70
        if bsz:
            hyper.dynamic.bsz = bsz
        else:
            if self.simple_mode:
                hyper.dynamic.bsz = 32
            else:
                try:
                    gpus = tf.config.list_physical_devices('GPU')
                    hyper.dynamic.bsz = 48 if gpus else 32
                except:
                    hyper.dynamic.bsz = 32
        if not self.simple_mode:
            try:
                tf.keras.mixed_precision.set_global_policy('mixed_float16')
            except Exception:
                pass
        if lr:
            initial_lr = lr
        else:
            initial_lr = 3e-5
        hyper.dynamic.initial_lr = initial_lr
        hyper.dynamic.opt = k.optimizers.Adam(learning_rate=initial_lr, clipnorm=5.0)
        if not self.simple_mode:
            lr_scheduler = self.create_lr_scheduler()
            self.callbacks.insert(1, lr_scheduler)
        else:
            lr_scheduler = self.create_cosine_decay_scheduler()
            self.callbacks.insert(0, lr_scheduler)
        if self.dm is None:
            raise ValueError("模型未初始化，请先调用 setup()")
        if self.simple_mode:
            self.builder.compile(self.dm, opt=hyper.dynamic.opt)
        else:
            self.builder.set_loss()
            self.dm.compile(
                optimizer=hyper.dynamic.opt,
                loss=self.builder.losses,
                loss_weights=self.builder.weights,
                metrics=self.builder.metrics,
                run_eagerly=False
            )
        return self.dm, self.novo

    def run(self):
        callbacks = self.callbacks + [self.his]
        if hasattr(self, 'confusion_matrix_callback'):
            val_gen = self.data_generator(self.valset, training=0, shuffle=0)
            self.confusion_matrix_callback.validation_data = val_gen
            callbacks.append(self.confusion_matrix_callback)
        train_gen = self.data_generator(self.trainingset)
        val_gen = self.data_generator(self.valset, training=0, shuffle=0)
        try:
            history = self.dm.fit(train_gen, epochs=hyper.dynamic.eps,
                        validation_data=val_gen,
                        verbose=1, callbacks=callbacks)
            if history is not None and history.history:
                acc_key = None
                val_acc_key = None

                # Prefer peptide prediction metrics (peps) if present
                for key in history.history.keys():
                    kl = key.lower()
                    if 'peps' in kl and 'acc' in kl and 'val' not in kl:
                        acc_key = key
                        break
                for key in history.history.keys():
                    kl = key.lower()
                    if 'peps' in kl and 'acc' in kl and 'val' in kl:
                        val_acc_key = key
                        break

                # Fallback to first-found acc / val_acc if peps-specific not found
                if acc_key is None:
                    for key in history.history.keys():
                        if 'acc' in key.lower() and 'val' not in key:
                            acc_key = key
                            break
                if val_acc_key is None:
                    for key in history.history.keys():
                        if 'val' in key and 'acc' in key.lower():
                            val_acc_key = key
                            break

                # Final fallbacks used previously
                if acc_key is None:
                    acc_key = 'mask_accuracy_metric' if 'mask_accuracy_metric' in history.history else 'peps_mask_acc'
                if val_acc_key is None:
                    val_acc_key = 'val_mask_accuracy_metric' if 'val_mask_accuracy_metric' in history.history else 'val_peps_mask_acc'

                best_train_acc = max(history.history[acc_key]) if acc_key in history.history else None
                best_val_acc = max(history.history[val_acc_key]) if val_acc_key in history.history else None
                best_epoch = np.argmax(history.history[val_acc_key]) + 1 if val_acc_key in history.history else None

                if best_train_acc is not None:
                    print(f"最佳训练准确率 ({acc_key}): {best_train_acc:.4f}")
                else:
                    print("未找到训练准确率指标")

                if best_val_acc is not None:
                    print(f"最佳验证准确率 ({val_acc_key}) @epoch {best_epoch}: {best_val_acc:.4f}")
                else:
                    print("未找到验证准确率指标")
        except Exception as e:
            print(f"训练过程中出现异常: {e}")
            import traceback
            traceback.print_exc()
            history = None
        try:
            self.save_task_weights()
            if history is not None:
                self._plot_training_history(history)
        except Exception as e:
            print(f"保存权重或生成图表时出错: {e}")
        return history

    def _plot_training_history(self, history):
        try:
            plt.figure(figsize=(15, 10))

            acc_key = None
            val_acc_key = None

            # Prefer peptide prediction metrics (peps) if present
            for key in history.history.keys():
                kl = key.lower()
                if 'peps' in kl and 'acc' in kl and 'val' not in kl:
                    acc_key = key
                    break
            for key in history.history.keys():
                kl = key.lower()
                if 'peps' in kl and 'acc' in kl and 'val' in kl:
                    val_acc_key = key
                    break

            # Fallback to first-found acc / val_acc if peps-specific not found
            if acc_key is None:
                for key in history.history.keys():
                    if 'acc' in key.lower() and 'val' not in key:
                        acc_key = key
                        break
            if val_acc_key is None:
                for key in history.history.keys():
                    if 'val' in key and 'acc' in key.lower():
                        val_acc_key = key
                        break

            # Final fallbacks
            if acc_key is None:
                acc_key = 'mask_accuracy_metric' if 'mask_accuracy_metric' in history.history else 'peps_mask_acc'
            if val_acc_key is None:
                val_acc_key = 'val_mask_accuracy_metric' if 'val_mask_accuracy_metric' in history.history else 'val_peps_mask_acc'

            plt.subplot(2, 3, 1)
            if acc_key in history.history:
                plt.plot(history.history[acc_key], label='Train Accuracy', linewidth=2)
            if val_acc_key in history.history:
                plt.plot(history.history[val_acc_key], label='Validation Accuracy', linewidth=2)

            if 'peps_precision_metric' in history.history:
                plt.plot(history.history['peps_precision_metric'], label='Train Precision', linewidth=1, linestyle='--', alpha=0.7)
            if 'val_peps_precision_metric' in history.history:
                plt.plot(history.history['val_peps_precision_metric'], label='Val Precision', linewidth=1, linestyle='--', alpha=0.7)
            if 'peps_recall_metric' in history.history:
                plt.plot(history.history['peps_recall_metric'], label='Train Recall', linewidth=1, linestyle='--', alpha=0.7)
            if 'val_peps_recall_metric' in history.history:
                plt.plot(history.history['val_peps_recall_metric'], label='Val Recall', linewidth=1, linestyle='--', alpha=0.7)
            if 'peps_f1_metric' in history.history:
                plt.plot(history.history['peps_f1_metric'], label='Train F1', linewidth=1, linestyle='--', alpha=0.7)
            if 'val_peps_f1_metric' in history.history:
                plt.plot(history.history['val_peps_f1_metric'], label='Val F1', linewidth=1, linestyle='--', alpha=0.7)

            plt.title('Model Accuracy & Metrics', fontsize=14, fontweight='bold')
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('Score', fontsize=12)
            plt.legend(fontsize=8, loc='best')
            plt.grid(True, alpha=0.3)

            plt.subplot(2, 3, 2)
            plt.plot(history.history['loss'], label='Train Loss', linewidth=2)
            plt.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
            plt.title('Model Loss', fontsize=14, fontweight='bold')
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('Loss', fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)

            plt.subplot(2, 3, 3)
            if 'lr' in history.history:
                plt.plot(history.history['lr'], label='Learning Rate', linewidth=2, color='red')
                plt.title('Learning Rate', fontsize=14, fontweight='bold')
                plt.xlabel('Epoch', fontsize=12)
                plt.ylabel('Learning Rate', fontsize=12)
                plt.yscale('log')
                plt.grid(True, alpha=0.3)
            else:

                epochs = range(1, len(history.history[acc_key]) + 1)
                if hasattr(hyper.dynamic, 'scheduler_type'):
                    if hyper.dynamic.scheduler_type == 'cosine_decay':
                        lrs = [hyper.dynamic.initial_lr * 0.5 * (1 + np.cos(np.pi * (epoch-1) / hyper.dynamic.eps)) for epoch in epochs]
                        plt.plot(epochs, lrs, label='Cosine Decay LR', linewidth=2, color='red')
                        plt.title('Learning Rate (Cosine Decay)', fontsize=14, fontweight='bold')
                        plt.xlabel('Epoch', fontsize=12)
                        plt.ylabel('Learning Rate', fontsize=12)
                        plt.yscale('log')
                        plt.grid(True, alpha=0.3)
                    else:
                        plt.text(0.5, 0.5, f'Learning Rate\n{hyper.dynamic.scheduler_type}', ha='center', va='center',
                                transform=plt.gca().transAxes, fontsize=12)
                        plt.title('Learning Rate', fontsize=14, fontweight='bold')
                else:
                    plt.text(0.5, 0.5, 'Learning Rate\nNot Available', ha='center', va='center',
                            transform=plt.gca().transAxes, fontsize=12)
                    plt.title('Learning Rate', fontsize=14, fontweight='bold')

            plt.subplot(2, 3, 4)
            if 'peps_loss' in history.history:
                plt.plot(history.history['peps_loss'], label='Train Peps Loss', linewidth=2)
                plt.plot(history.history['val_peps_loss'], label='Val Peps Loss', linewidth=2)
                plt.title('Peptide Loss', fontsize=14, fontweight='bold')
                plt.xlabel('Epoch', fontsize=12)
                plt.ylabel('Loss', fontsize=12)
                plt.legend(fontsize=10)
                plt.grid(True, alpha=0.3)

            plt.subplot(2, 3, 5)
            epochs = range(1, len(history.history[acc_key]) + 1)
            if acc_key in history.history:
                plt.plot(epochs, history.history[acc_key], 'b-', label='Train Acc', linewidth=2)
                plt.fill_between(epochs, history.history[acc_key], alpha=0.3, color='blue')
            if val_acc_key in history.history:
                plt.plot(epochs, history.history[val_acc_key], 'r-', label='Val Acc', linewidth=2)
                plt.fill_between(epochs, history.history[val_acc_key], alpha=0.3, color='red')
            plt.title('Training Progress', fontsize=14, fontweight='bold')
            plt.xlabel('Epoch', fontsize=12)
            plt.ylabel('Accuracy', fontsize=12)
            plt.legend(fontsize=10)
            plt.grid(True, alpha=0.3)

            plt.subplot(2, 3, 6)
            plt.axis('off')
            info_text = f"""
训练信息:
- 总轮数: {len(history.history[acc_key])}
- 最佳验证准确率: {max(history.history[val_acc_key]) if val_acc_key in history.history else 'N/A'}
- 最佳训练准确率: {max(history.history[acc_key]) if acc_key in history.history else 'N/A'}
- 最终训练准确率: {history.history[acc_key][-1] if acc_key in history.history else 'N/A'}
- 最终验证准确率: {history.history[val_acc_key][-1] if val_acc_key in history.history else 'N/A'}
- 最佳轮数: {np.argmax(history.history[val_acc_key]) + 1 if val_acc_key in history.history else 'N/A'}
- Batch Size: {hyper.dynamic.bsz}
- 初始学习率: {hyper.dynamic.initial_lr:.2e}
- 学习率调度: {getattr(hyper.dynamic, 'scheduler_type', 'Unknown')}
- 模式: {'简化模式' if self.simple_mode else '完整模式'}
            """
            plt.text(0.1, 0.9, info_text, transform=plt.gca().transAxes,
                    fontsize=10, verticalalignment='top', fontfamily='monospace',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))

            plt.tight_layout()
            plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
            plt.savefig('training_history.pdf', bbox_inches='tight')
            plt.close()

            import json
            training_summary = {
                'best_val_accuracy': float(max(history.history[val_acc_key])) if val_acc_key in history.history else None,
                'best_train_accuracy': float(max(history.history[acc_key])) if acc_key in history.history else None,
                'final_train_accuracy': float(history.history[acc_key][-1]) if acc_key in history.history else None,
                'final_val_accuracy': float(history.history[val_acc_key][-1]) if val_acc_key in history.history else None,
                'best_epoch': int(np.argmax(history.history[val_acc_key]) + 1) if val_acc_key in history.history else None,
                'total_epochs': int(len(history.history[acc_key])) if acc_key in history.history else 0,
                'initial_learning_rate': float(hyper.dynamic.initial_lr),
                'learning_rate_scheduler': str(getattr(hyper.dynamic, 'scheduler_type', 'Unknown')),
                'mode': 'simple' if self.simple_mode else 'full',
                'accuracy_metric_name': acc_key,
                'val_accuracy_metric_name': val_acc_key,
                'history_keys': list(history.history.keys()),
                'training_history': {k: [float(x) for x in v] for k, v in history.history.items()}
            }

            with open('training_summary.json', 'w') as f:
                json.dump(training_summary, f, indent=2)
        except Exception:
            pass

    def save_task_weights(self):
        import os
        import json
        try:
            full_model = self.dm

            def save_stats_json(prefix, weights):
                stats = {
                    'num_params': len(weights),
                    'params': []
                }
                for idx, w in enumerate(weights):
                    if w is None:
                        stats['params'].append({
                            'name': f'W{idx}',
                            'shape': None,
                            'mean': None,
                            'std': None,
                            'min': None,
                            'max': None,
                            'l2_norm': None
                        })
                        continue
                    stats['params'].append({
                        'name': f'W{idx}',
                        'shape': list(w.shape),
                        'mean': float(np.mean(w)),
                        'std': float(np.std(w)),
                        'min': float(np.min(w)),
                        'max': float(np.max(w)),
                        'l2_norm': float(np.linalg.norm(w))
                    })
                with open(f"{prefix}_weights_stats.json", 'w') as f:
                    json.dump(stats, f, indent=2)

            ccs_layer = None
            mass_layer = None
            charge_layer = None

            for layer in full_model.layers:
                if hasattr(layer, 'name'):
                    if layer.name == 'ccs':
                        ccs_layer = layer
                    elif layer.name == 'mass':
                        mass_layer = layer
                    elif layer.name == 'charge':
                        charge_layer = layer

            if ccs_layer is not None:
                ccs_weights = ccs_layer.get_weights()
                np.savez('ccs_weights.npz',
                        kernel=ccs_weights[0] if len(ccs_weights) > 0 else None,
                        bias=ccs_weights[1] if len(ccs_weights) > 1 else None)
                save_stats_json('ccs', ccs_weights)

            if mass_layer is not None:
                mass_weights = mass_layer.get_weights()
                np.savez('mass_weights.npz',
                        kernel=mass_weights[0] if len(mass_weights) > 0 else None,
                        bias=mass_weights[1] if len(mass_weights) > 1 else None)
                save_stats_json('mass', mass_weights)

            if charge_layer is not None:
                charge_weights = charge_layer.get_weights()
                np.savez('charge_weights.npz',
                        kernel=charge_weights[0] if len(charge_weights) > 0 else None,
                        bias=charge_weights[1] if len(charge_weights) > 1 else None)
                save_stats_json('charge', charge_weights)

            weight_stats = {
                'ccs': {
                    'found': ccs_layer is not None,
                    'weights_shape': [list(w.shape) for w in ccs_weights] if ccs_layer is not None else None,
                    'weights_mean': [float(np.mean(w)) for w in ccs_weights] if ccs_layer is not None else None,
                    'weights_std': [float(np.std(w)) for w in ccs_weights] if ccs_layer is not None else None
                },
                'mass': {
                    'found': mass_layer is not None,
                    'weights_shape': [list(w.shape) for w in mass_weights] if mass_layer is not None else None,
                    'weights_mean': [float(np.mean(w)) for w in mass_weights] if mass_layer is not None else None,
                    'weights_std': [float(np.std(w)) for w in mass_weights] if mass_layer is not None else None
                },
                'charge': {
                    'found': charge_layer is not None,
                    'weights_shape': [list(w.shape) for w in charge_weights] if charge_layer is not None else None,
                    'weights_mean': [float(np.mean(w)) for w in charge_weights] if charge_layer is not None else None,
                    'weights_std': [float(np.std(w)) for w in charge_weights] if charge_layer is not None else None
                }
            }

            with open('task_weights_stats.json', 'w') as f:
                json.dump(weight_stats, f, indent=2)
        except Exception:
            pass

    def mass_constrained_refine(self, seq_probs, precursor_mass, ppm_th=10):
        import numpy as np

        aa_masses = {
            'A': 71.037114, 'R': 156.101111, 'N': 114.042927, 'D': 115.026943,
            'C': 103.009185, 'E': 129.042593, 'Q': 128.058578, 'G': 57.021464,
            'H': 137.058912, 'I': 113.084064, 'L': 113.084064, 'K': 128.094963,
            'M': 131.040485, 'F': 147.068414, 'P': 97.052764, 'S': 87.032028,
            'T': 101.047679, 'W': 186.079313, 'Y': 163.063329, 'V': 99.068414
        }

        def theoretical_mass(seq_indices):
            mass = 18.010565
            for idx in seq_indices:
                if 0 < idx < len(Alist):
                    aa = Alist[idx]
                    if aa in aa_masses:
                        mass += aa_masses[aa]
            return mass

        def ppm_error(theoretical, experimental):
            if experimental == 0:
                return float('inf')
            return abs(theoretical - experimental) / experimental * 1e6

        seq = np.argmax(seq_probs, axis=-1)

        initial_mass = theoretical_mass(seq)
        if ppm_error(initial_mass, precursor_mass) <= ppm_th:
            return seq

        for pos in range(len(seq)):
            if seq[pos] == 0:
                continue

            sorted_indices = np.argsort(seq_probs[pos])
            second_best = sorted_indices[-2]

            seq_try = seq.copy()
            seq_try[pos] = second_best

            try_mass = theoretical_mass(seq_try)
            if ppm_error(try_mass, precursor_mass) <= ppm_th:
                return seq_try

        return seq

    def evaluate_with_mass_constraint(self, test_data, ppm_threshold=10):
        correct_sequences = 0
        total_sequences = 0

        for batch in test_data:
            inputs, labels = batch

            predictions = self.dm.predict(inputs, verbose=0)
            if isinstance(predictions, list):
                seq_probs = predictions[0]
            else:
                seq_probs = predictions

            precursor_masses = inputs[1][:, 0] * hyper.mz_max

            for i in range(len(seq_probs)):
                refined_seq = self.mass_constrained_refine(
                    seq_probs[i], precursor_masses[i], ppm_threshold
                )

                true_seq = np.argmax(labels['peps'][i], axis=-1)

                valid_positions = true_seq > 0
                if np.sum(valid_positions) > 0:
                    accuracy = np.mean(refined_seq[valid_positions] == true_seq[valid_positions])
                    if accuracy == 1.0:
                        correct_sequences += 1
                total_sequences += 1

        return correct_sequences / total_sequences if total_sequences > 0 else 0.0


if __name__ == "__main__":
    manager = train_mgr(simple_mode=False, use_ema_for_eval=ABLATION["use_ema_eval"])
    dm, novo = manager.setup(summary=True, 
                             norm=ABLATION["norm"], 
                             use_tcn=ABLATION["use_tcn"], 
                             use_bottomup=ABLATION["use_bottomup"])
    manager.compile()
    try:
        manager.prepare_data()
        manager.run()
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
