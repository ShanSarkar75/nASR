"""
nASR: End-to-end trainable neural artifact subspace reconstruction.

Standalone extraction from ModelFactory_v5.py. The nASR computation and
defaults are retained from the tested implementation. Input tensors must have
shape (batch, channels, samples).
"""

import os
os.environ["KERAS_BACKEND"] = "tensorflow"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.constraints import NonNeg
from tensorflow.keras.initializers import Constant
from tensorflow.keras.layers import Layer
from tensorflow.keras.utils import register_keras_serializable


__all__ = ["nASR_NHoodMean", "WtReconLayer", "nHOOD_MASK_2D"]


# Defaults copied from Constants_v0.py and ModelFactory_v5.py.
TOTAL_CH = 28
WINDOW = 256
STRIDE = 20
K_OFFSET = 0.1
Z_SCORE = True
nSIGMA = 0.9
INIT_K = nSIGMA**2 - K_OFFSET
INIT_L = 0.5
nHOOD_RECON = True
NON_OVERLAP = True

NEIGHBOUR_CH_DICT = {
    0: [1, 2, 3], 1: [0, 2, 11], 2: [0, 1, 3, 7, 11],
    3: [0, 2, 4, 6], 4: [3, 5, 6], 5: [4, 6, 21, 23],
    6: [3, 4, 5, 8], 7: [2, 8, 11, 13], 8: [6, 7, 9, 10],
    9: [8, 18, 19, 21], 10: [8, 24, 25, 26],
    11: [1, 2, 7, 12, 13], 12: [11, 13, 14, 15],
    13: [7, 11, 12, 14, 15, 24], 14: [12, 13, 15, 24],
    15: [12, 13, 14, 24], 16: [17, 18, 20, 26],
    17: [16, 18, 20, 26], 18: [9, 16, 17, 19, 20, 26],
    19: [9, 18, 20, 21, 22], 20: [16, 17, 18, 19],
    21: [5, 9, 19, 22, 23], 22: [19, 21, 23], 23: [5, 21, 22],
    24: [10, 13, 14, 15, 25, 27], 25: [10, 24, 26, 27],
    26: [10, 16, 17, 18, 25, 27], 27: [24, 25, 26],
}


def nHoodMaskFunc(HoodDict):
    TotalCh = len(HoodDict)
    HoodMask = np.zeros((TotalCh, TotalCh), dtype=np.float32)
    for ch in range(TotalCh):
        Neighbours = HoodDict[ch]
        for n in Neighbours:
            HoodMask[ch, n] = 1.0
    return HoodMask


nHOOD_MASK_2D = nHoodMaskFunc(NEIGHBOUR_CH_DICT)


@tf.function(reduce_retracing=True)
def PrintTensor(Tensor, Name="", PrintFull=False):
    """Debug tensor printer copied from the tested model factory interface."""
    tf.print(Name, "shape:", tf.shape(Tensor), "dtype:", Tensor.dtype)
    if PrintFull:
        tf.print(Tensor, summarize=-1)


@register_keras_serializable()
class nASR_NHoodMean(Layer):
    def __init__(self,
                 TotalCh=TOTAL_CH,
                 WinSize=WINDOW,
                 StrideBy=STRIDE,
                 MinK=K_OFFSET,
                 InitK=INIT_K,
                 InitL=INIT_L,
                 tauD=20,
                 tauL=20,
                 RefMu=None,
                 RefSigma=None,
                 nHoodMask=nHOOD_MASK_2D,
                 nHoodFlag=nHOOD_RECON,
                 SlidingWin=NON_OVERLAP,
                 zScoreNorm=Z_SCORE,
                 Print=False,
                 name=None,
                 **kwargs):
        super(nASR_NHoodMean, self).__init__(name=name, **kwargs)
        self.TotalCh = TotalCh
        self.WinSize = WinSize
        self.SlidingWin = SlidingWin
        self.StrideBy = StrideBy

        if MinK < 0.1:
            MinK = 0.1
            print("MinK should be >= 1: Using MinK=%0.2f" % MinK)
        self.MinK = MinK

        if InitK < 0.0:
            InitK = 0.01
            print("InitK should be > 0: Using InitK=%0.2f" % InitK)
        self.InitK = InitK

        if InitL < 0.1:
            InitL = 0.1
            print("InitL should be > 0: Using InitL=%0.2f" % InitL)
        self.InitL = InitL

        if tauD < 2:
            tauD = 2
            print("tauD should be >= 2: Using tauD = %0.2f" % tauD)
        self.tauD = tauD

        if tauL < 2:
            tauL = 2
            print("tauL should be >= 2: Using tauL = %0.2f" % tauL)
        self.tauL = tauL
        self.zScoreNorm = zScoreNorm

        if zScoreNorm:
            self.RefMu = np.zeros(TotalCh, dtype=np.float32)
            self.RefSigma = np.ones(TotalCh, dtype=np.float32)
        else:
            self.RefMu = np.array(
                RefMu if RefMu is not None else [0] * TotalCh,
                dtype=np.float32,
            )
            self.RefSigma = np.array(
                RefSigma if RefSigma is not None else [1] * TotalCh,
                dtype=np.float32,
            )

        self.nHoodFlag = nHoodFlag
        if self.nHoodFlag:
            self.nHoodMask = np.array(nHoodMask, dtype=np.float32)
        else:
            self.nHoodMask = np.zeros((TotalCh, TotalCh), dtype=np.float32)
        self.Print = Print

    def build(self, input_shape):
        self.K = self.add_weight(
            name="k", shape=(), initializer=Constant(self.InitK),
            trainable=True, dtype=tf.float32, constraint=NonNeg(),
        )
        self.L = self.add_weight(
            name="L", shape=(), initializer=Constant(self.InitL),
            trainable=True, dtype=tf.float32, constraint=NonNeg(),
        )
        if self.nHoodFlag:
            self.nHoodMat = tf.constant(self.nHoodMask, dtype=tf.float32)
        super(nASR_NHoodMean, self).build(input_shape)

    def call(self, inputs, InitK=None, training=None):
        if InitK is not None:
            self.K.assign(InitK)

        X = inputs
        X = tf.cast(X, tf.float32)

        if self.Print:
            print("X:", X.shape)
            tf.debugging.assert_equal(
                tf.shape(X)[-1], self.WinSize, message="x last dim != WinSize"
            )
            tf.debugging.assert_equal(
                tf.shape(X)[-2], self.TotalCh, message="x channel dim != TotalCh"
            )

        B = tf.shape(X)[0]
        if B is None:
            raise ValueError("Batch size is None")
        else:
            B = tf.squeeze(B)
        if self.Print:
            print(f"B: {B}")

        if self.SlidingWin:
            xMean = tf.reduce_mean(
                X[:, :, -self.StrideBy:], axis=-1, keepdims=True
            )
            x = X[:, :, -self.StrideBy:] - xMean
        else:
            xMean = tf.reduce_mean(X, axis=-1, keepdims=True)
            x = X - xMean

        CovMat = tf.matmul(x, x, transpose_b=True) / (x.shape[-1] - 1)
        M = CovMat
        D, V = tf.linalg.eigh(M)
        if self.Print:
            PrintTensor(D, Name=f"eigenvalue (D): {D.dtype}   {D.shape}")
            PrintTensor(V, Name=f"eigenvector(V): {V.dtype}   {V.shape}")

        Offset = tf.cast(self.MinK, dtype=tf.float32)
        StdDev = tf.cast(self.RefSigma, dtype=tf.float32)
        Mean = tf.cast(self.RefMu, dtype=tf.float32)
        Th = ((self.K + Offset) * StdDev * StdDev) + Mean

        xTh = tf.reshape(Th, (1, 1, self.TotalCh))
        Check = tf.abs(V * xTh)
        Check = tf.reduce_sum(Check, axis=1)

        DiffDC = D - Check
        Scale = tf.reduce_mean(tf.abs(DiffDC), axis=-1, keepdims=True)
        ScaleSafe = tf.maximum(Scale, 1e-6)
        NormDiff = DiffDC / ScaleSafe

        DiscardSoft = tf.sigmoid(self.tauD * NormDiff)
        DiscardHard = tf.round(DiscardSoft)
        Discard = DiscardSoft + tf.stop_gradient(DiscardHard - DiscardSoft)
        Discard = tf.expand_dims(Discard, axis=1)

        dV = tf.square(Discard * V)
        Spread = tf.reduce_sum(dV, -1, keepdims=False)

        NoiseSoft = tf.sigmoid(self.tauL * (Spread - self.L))
        NoiseHard = tf.round(NoiseSoft)
        Noise = NoiseSoft + tf.stop_gradient(NoiseHard - NoiseSoft)
        NoiseEx = tf.expand_dims(Noise, axis=-1)

        GoodMask = 1.0 - NoiseEx
        nGood = tf.reduce_sum(GoodMask, axis=1, keepdims=True)
        nGoodSafe = tf.maximum(nGood, 1.0)
        CleanAv = tf.reduce_sum(X * GoodMask, axis=1, keepdims=True) / nGoodSafe
        CleanAv = tf.where(nGood > 0.0, CleanAv, tf.zeros_like(CleanAv))
        fX = X * GoodMask + CleanAv * NoiseEx

        if self.nHoodFlag:
            nHoodMatEx = tf.reshape(
                self.nHoodMat, (1, self.TotalCh, self.TotalCh)
            )
            fXt = tf.transpose(fX, perm=[0, 2, 1])
            nHoodSum = tf.matmul(
                fXt, tf.transpose(nHoodMatEx, perm=[0, 2, 1])
            )
            nHoodSum = tf.transpose(nHoodSum, perm=[0, 2, 1])
            nHoodCount = tf.reduce_sum(self.nHoodMat, axis=1)
            nHoodCount = tf.reshape(
                tf.maximum(nHoodCount, 1.0), (1, self.TotalCh, 1)
            )
            nHoodMean = nHoodSum / nHoodCount
            ReconEEG = fX * GoodMask + nHoodMean * NoiseEx
        else:
            ReconEEG = fX

        if self.Print:
            PrintTensor(
                tf.squeeze(NoiseEx, axis=-1),
                Name=f"NoiseEx: {NoiseEx.shape} {NoiseEx.dtype}",
            )

            def fmt3(x):
                return tf.strings.as_string(
                    tf.round(x * 1000) / 1000, precision=3
                )

            training_flag = tf.cast(
                False if training is None else training, tf.bool
            )
            tf.cond(
                training_flag,
                lambda: tf.print(
                    "D[mn/mx/av]:", fmt3(tf.reduce_min(D)),
                    fmt3(tf.reduce_max(D)), fmt3(tf.reduce_mean(D)),
                    "| Ck[mn/mx]:", fmt3(tf.reduce_min(Check)),
                    fmt3(tf.reduce_max(Check)),
                    "| Dff max:", fmt3(tf.reduce_max(DiffDC)),
                    "| Dsc sum:", fmt3(tf.reduce_sum(Discard)),
                    "| Spd max:", fmt3(tf.reduce_max(Spread)),
                    "| K:", fmt3(self.K), "| L:", fmt3(self.L),
                    output_stream=sys.stdout, summarize=-1,
                ),
                lambda: tf.no_op(),
            )

        return ReconEEG, NoiseEx

    @classmethod
    def from_config(cls, config):
        for Key in ["nHoodMask", "RefMu", "RefSigma"]:
            if Key in config and isinstance(config[Key], list):
                config[Key] = np.array(config[Key], dtype=np.float32)
        return cls(**config)

    def get_config(self):
        config = super().get_config()
        config.update({
            "TotalCh": self.TotalCh,
            "WinSize": self.WinSize,
            "StrideBy": self.StrideBy,
            "MinK": self.MinK,
            "InitK": self.InitK,
            "InitL": self.InitL,
            "tauD": self.tauD,
            "tauL": self.tauL,
            "RefMu": self.RefMu.tolist(),
            "RefSigma": self.RefSigma.tolist(),
            "nHoodMask": self.nHoodMask.tolist(),
            "nHoodFlag": self.nHoodFlag,
            "SlidingWin": self.SlidingWin,
            "zScoreNorm": self.zScoreNorm,
            "Print": self.Print,
        })
        return config


@register_keras_serializable()
class WtReconLayer(Layer):
    def __init__(self, TotalCh=TOTAL_CH, WinSize=WINDOW, name=None, **kwargs):
        super(WtReconLayer, self).__init__(name=name, **kwargs)
        self.TotalCh = TotalCh
        self.WinSize = WinSize

    def build(self, input_shape):
        self.W = self.add_weight(
            name="w", shape=(self.TotalCh,), initializer=Constant(1.0),
            trainable=True, dtype=tf.float32, constraint=NonNeg(),
        )
        super(WtReconLayer, self).build(input_shape)

    def call(self, inputs):
        ReconEEG, Mask = inputs
        iMask = 1.0 - Mask
        ExpandedWts = tf.expand_dims(self.W, axis=0)
        ExpandedWts = tf.expand_dims(ExpandedWts, axis=-1)
        UpdatedMask = Mask * ExpandedWts
        ReconEEG = (ReconEEG * iMask) + (ReconEEG * UpdatedMask)
        return ReconEEG

    def get_config(self):
        config = super().get_config()
        config.update({"TotalCh": self.TotalCh, "WinSize": self.WinSize})
        return config
