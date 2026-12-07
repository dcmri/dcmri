from copy import deepcopy
import numpy as np

from dcmri.core.quantity import quantity_data
from dcmri.core.sequences import sequence_channels, get_sequence
from dcmri.core.module import Module, InvalidState
from dcmri.modules_relaxivity import ConcToRelax
from dcmri.modules_bloch import Magnetization
from dcmri.functions_signal import signal_rice


# +--------------------------------------------------------------------------------------------------+
# |                                   Signal - all configs (n = 3)                                   |
# +-----------+----------------------------------------------------------------------------+---------+
# | Key       | Values                                                                     | Default |
# +-----------+----------------------------------------------------------------------------+---------+
# | magnitude | False, True                                                                | True    |
# | trigger   | False, True                                                                | False   |
# | calibrate | False, True                                                                | False   |
# +--------------------------------------------------------------------------------------------------+

# +------------------------------------------------------------------------------------------------------------+
# |                                        Signal - all inputs (n = 7)                                         |
# +--------+------+-------------------------------+-----------------+------+---------------+-------+-----------+
# | Key    | Unit | Name                          | Group           | Init | Bounds        | DICOM | OSIPI     |
# +--------+------+-------------------------------+-----------------+------+---------------+-------+-----------+
# | NSR    |      | noise-to-signal ratio         | Signal          | 0.0  | (0, 100000.0) |       |           |
# | S0     | a.u. | signal scaling factor         | Signal          | 1.0  | (0, 5)        |       | Q.MS1.010 |
# | Scal   | a.u. | calibration signal            | Signal          | 1.0  | (0, 5)        |       | Q.MS1.002 |
# | iScal  |      | indices of calibration signal | Signal          | 0    |               |       |           |
# | iStrig |      | indices of the signal trigger | Signal          | None |               |       |           |
# +--------+------+-------------------------------+-----------------+------+---------------+-------+-----------+
# | M      | A/cm | magnetization                 | Electromagnetic | 1    | (0, 5)        |       |           |
# | tM     | sec  | magnetization time points     | Electromagnetic | 0.0  |               |       |           |
# +------------------------------------------------------------------------------------------------------------+

# +------------------------------------------------------------------------------------------+
# |                               Signal - all outputs (n = 3)                               |
# +-----+------+-----------------------+-----------------+------+--------+-------+-----------+
# | Key | Unit | Name                  | Group           | Init | Bounds | DICOM | OSIPI     |
# +-----+------+-----------------------+-----------------+------+--------+-------+-----------+
# | S   | a.u. | signal                | Signal          | 1.0  | (0, 5) |       |           |
# | S0  | a.u. | signal scaling factor | Signal          | 1.0  | (0, 5) |       | Q.MS1.010 |
# | tS  | sec  | signal time points    | Signal          | 0.0  |        |       |           |
# +------------------------------------------------------------------------------------------+

class Signal(Module):
    """Convert magnetization time courses into a measured MR signal.

    The transverse (x, y) components of the magnetization are summed over
    compartments and scaled by the equilibrium signal ``S0``. Optionally, the
    magnitude is taken and Rician noise is added, the signal is sampled at
    triggered time points only, and ``S0`` is estimated from a calibration
    measurement instead of being supplied.

    Configurations
    --------------
    magnitude : bool, default True
        If True, return the magnitude of the (x, y) signal with Rician noise
        added, giving one component. The noise standard deviation is
        ``NSR`` times the baseline signal (see ``NSR``). If False, return
        the noise-free signal as two components (x, y).
    trigger : bool, default False
        If True, keep only the time points listed in ``iStrig`` (e.g. to
        model triggered acquisitions). If ``iStrig`` is None, no time points
        are removed.
    calibrate : bool, default False
        If False, ``S0`` is an input and the signal is ``S0 * M_xy``. If True,
        the signal is first computed with ``S0 = 1``, then ``S0`` is estimated
        as the mean ratio between the measured calibration signal ``Scal`` and
        the simulated signal at time points ``iScal``, and returned as an
        output. The signal is then rescaled by this ``S0``.

    Inputs
    ------
    tM : array_like, shape (times,)
        Time points of the magnetization.
    M : ndarray, shape (channels, components, compartments, times)
        Magnetization. Only the first two components (x, y) are used; they
        are summed over compartments.
    S0 : array_like
        Equilibrium signal. Required if ``calibrate`` is False.
    NSR : float
        Noise-to-signal ratio. The standard deviation of the Rician noise is
        ``NSR * Sb``, where ``Sb`` is the baseline signal: the magnitude
        signal at the first time point, averaged over channels and taken
        before any triggering. Noise is therefore proportional to the
        baseline signal, and is zero if the baseline is zero. When
        ``calibrate`` is True, the noise is added to the normalized
        (``S0 = 1``) signal and scales with ``S0`` afterwards, so the
        relative noise level is preserved. Required if ``magnitude`` is True.
    iScal : ndarray of int
        Indices of the time points used for calibration. Required if
        ``calibrate`` is True. If ``trigger`` is also True, the indices refer
        to the time points that remain after triggering.
    Scal : ndarray, shape (channels, components, len(iScal))
        Measured signal at the calibration time points. Required if
        ``calibrate`` is True.
    iStrig : ndarray of int or bool
        Indices (or mask) of the time points to keep. Required if ``trigger``
        is True.

    Outputs
    -------
    tS : ndarray, shape (times,)
        Time points of the signal (a subset of ``tM`` if ``trigger`` is True).
    S : ndarray, shape (channels, components, times)
        Signal, with one component if ``magnitude`` is True, otherwise two.
    S0 : float
        Estimated equilibrium signal. Only returned if ``calibrate`` is True.

    Raises
    ------
    ValueError
        If ``M`` is not a 4D array.
    """
    _options = {
        'magnitude': {False, True},
        'trigger': {False, True},
        'calibrate': {False, True},
    }
    _default_state = {
        'magnitude': True,
        'trigger': False,
        'calibrate': False,
    }
    def _inputs(self) -> set:
        inputs = {'tM', 'M'} 
        if self._state['magnitude']:
            inputs |= {'NSR'}
        if self._state['calibrate']:
            inputs |= {'iScal', 'Scal'} 
        else:
            inputs |= {'S0'}
        if self._state['trigger']:
            inputs |= {'iStrig'}
        return inputs
    
    def _outputs(self) -> set:
        outputs = {'tS', 'S'} # (channels, components, times)
        if self._state['calibrate']:
            outputs |= {'S0'}
        return outputs

    def _run(self, p: dict) -> dict:

        if p['M'].ndim not in [4]:
            raise ValueError("Magnetization M must be a 4D array with shape (channels, components, compartments, times)")
        # (channels, components, compartments, times)

        # Sum xy components over compartments
        Mxy = p['M'][:, :2, :, :].sum(axis=2) 
        # (channels, components, times)

        results = {}

        # Build signal
        tS = p['tM']
        if self._state['calibrate']:
            S = Mxy # normalized signal (S0=1)
        else:
            S = p['S0'] * Mxy
        
        if self._state['magnitude']:
            S = np.linalg.norm(S, axis=1, keepdims=True)
            Sb = np.mean(S[:, 0, 0])
            noise_sdev = p['NSR'] * Sb
            S = signal_rice(S, noise_sdev)
            # (channels, 1, times)

        if self._state['trigger']:
            if p['iStrig'] is not None:
                accept = p['iStrig']
                n = np.size(accept)
                tS = tS[:n][accept]
                S = S[:, :, :n][:, :, accept]
                # (channels, components, times)

        if self._state['calibrate']:
            s_cal_norm = S[:, :, p['iScal']]
            s_cal = p['Scal']
            nozero = np.where(s_cal_norm != 0)
            results['S0'] = np.mean(s_cal[nozero] / s_cal_norm[nozero])
            S *= results['S0']

        results |= {'tS': tS, 'S': S}  # (channels, components, times)
        return results

    def _default_data(self):
        return quantity_data(self._inputs())
    
    def _dummy_data(self, nt=5, nch=1):
        data = self._default_data()
        n_channels = nch
        components = 1 if self._state['magnitude'] else 2
        n0 = 1
        Scal = np.zeros((n_channels, components, n0))
        Scal[:, 0, :] = 1

        data |= {
            'tM': np.zeros(nt),
            'M': np.ones((n_channels, 3, 1, nt)), # (channels, components, compartments, times)
            'iScal': np.zeros(n0, dtype=int),
            'Scal': Scal, 
            'iStrig': np.zeros(n0, dtype=int),
        }
        return data


# +--------------------------------------------------------------------------------------------------+
# |                               RelaxToSignal - all configs (n = 6)                                |
# +-----------+-------------------------------------------------------------------------+------------+
# | Key       | Values                                                                  | Default    |
# +-----------+-------------------------------------------------------------------------+------------+
# | sequence  | 2D-DE-EPI, 2D-GE-EPI, 2D-SE-EPI, 2D-SPGR, 2D-SPGR-SS, 2D-SR-SPGR,       | 3D-SPGR-SS |
# |           | 3D-DE-EPI, 3D-GE-EPI, 3D-IR-SPGR, 3D-IR-SPGR-SS, 3D-IR-SS, 3D-PR-SPGR,  |            |
# |           | 3D-PR-SPGR-SS, 3D-PR-SS, 3D-SE-EPI, 3D-SPGR, 3D-SPGR-SS, 3D-SR-SPGR,    |            |
# |           | 3D-SR-SPGR-SS, 3D-SR-SS, ZTE-3D-IR-SPGR-SS, ZTE-3D-SPGR-SS              |            |
# | tof_corr  | False, True                                                             | False      |
# | inflow    | inlet, none, pool                                                       | none       |
# | magnitude | False, True                                                             | True       |
# | trigger   | False, True                                                             | False      |
# | calibrate | False, True                                                             | False      |
# +--------------------------------------------------------------------------------------------------+

# +---------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                     RelaxToSignal - all inputs (n = 35)                                                     |
# +--------+------------+---------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | Key    | Unit       | Name                                                    | Group           | Init  | Bounds        | DICOM | OSIPI     |
# +--------+------------+---------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | NSR    |            | noise-to-signal ratio                                   | Signal          | 0.0   | (0, 100000.0) |       |           |
# | S0     | a.u.       | signal scaling factor                                   | Signal          | 1.0   | (0, 5)        |       | Q.MS1.010 |
# | Scal   | a.u.       | calibration signal                                      | Signal          | 1.0   | (0, 5)        |       | Q.MS1.002 |
# | iScal  |            | indices of calibration signal                           | Signal          | 0     |               |       |           |
# | iStrig |            | indices of the signal trigger                           | Signal          | None  |               |       |           |
# +--------+------------+---------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | FA     | deg        | flip angle                                              | Sequence        | 15    | (0, 180)      |       |           |
# | Nk0    |            | number of acquired phase lines to the center of k-space | Sequence        | 64    | (0, 1000)     |       |           |
# | Nph    |            | number of acquired phase lines in k-space               | Sequence        | 128   | (0, 1000)     |       |           |
# | Nz     |            | number of slices in a multi-slice acquisition           | Sequence        | 64    | (0, 1000)     |       |           |
# | PA     | deg        | preparation Pulse Flip Angle                            | Sequence        | 90    | (0, 180)      |       |           |
# | SA     | deg        | saturation Slab Flip Angle                              | Sequence        | 0     | (0, 180)      |       |           |
# | TA     | sec        | acquisition time                                        | Sequence        | 2.0   | (0, 30)       |       |           |
# | TD     | sec        | prepulse delay                                          | Sequence        | 0.05  | (0, 1)        |       |           |
# | TE     | sec        | echo time                                               | Sequence        | 0.001 | (0, 10)       |       |           |
# | TE1    | sec        | first echo time in a multi-echo sequence                | Sequence        | 0.001 | (0, 1)        |       |           |
# | TE2    | sec        | second echo time in a multi-echo sequence               | Sequence        | 0.005 | (0, 1)        |       |           |
# | TP     | sec        | preparation delay                                       | Sequence        | 0.05  | (0, 1)        |       |           |
# | TR     | sec        | repetition time                                         | Sequence        | 0.005 | (0, 1)        |       |           |
# | iz     |            | slice number in a multi-slice acquisition               | Sequence        | 0     | (0, 1000)     |       |           |
# | tacq   | sec        | acquisition duration                                    | Sequence        | 240   | (0, 10000.0)  |       |           |
# | tstart | sec        | start of the acquisition                                | Sequence        | 0     | (0, 10000.0)  |       |           |
# +--------+------------+---------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | B1corr |            | B1-correction factor                                    | Electromagnetic | 1     | (0, 5)        |       |           |
# | Mzi    | A/cm       | longitudinal inlet magnetization                        | Electromagnetic | 1     | (0, 5)        |       |           |
# | R1     | Hz         | tissue R1                                               | Electromagnetic | 0.65  | (0, 5)        |       |           |
# | R1i    | Hz         | inlet R1                                                | Electromagnetic | 0.65  | (0, 5)        |       |           |
# | R2     | Hz         | tissue R2                                               | Electromagnetic | 2.0   | (0, 5)        |       |           |
# | R2s    | Hz         | tissue R2*                                              | Electromagnetic | 20    | (0, 5)        |       |           |
# | me     | A cm2/mL   | equilibrium magnetization                               | Electromagnetic | 1     | (0, 5)        |       |           |
# | tMi    | sec        | inlet magnetization time points                         | Electromagnetic | 0.0   |               |       |           |
# | tR     | sec        | relaxation rate time points                             | Electromagnetic | 0.0   |               |       |           |
# +--------+------------+---------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | Fwi    | mL/sec/cm3 | inflow in all water compartments                        | Physiological   | 0.02  | (0, 1)        |       |           |
# | Kw     | mL/sec/cm3 | water exchange matrix                                   | Physiological   | 0     | (0, 1)        |       |           |
# | TF     | sec        | inflow time                                             | Physiological   | 0.5   | (0, 10)       |       |           |
# | inlets |            | water inlet compartments                                | Physiological   | (0,)  |               |       |           |
# | vw     | mL/cm3     | water volume fraction                                   | Physiological   | 1     | (0, 1)        |       |           |
# +---------------------------------------------------------------------------------------------------------------------------------------------+

# +----------------------------------------------------------------------------------------------+
# |                             RelaxToSignal - all outputs (n = 5)                              |
# +-----+------+---------------------------+-----------------+------+--------+-------+-----------+
# | Key | Unit | Name                      | Group           | Init | Bounds | DICOM | OSIPI     |
# +-----+------+---------------------------+-----------------+------+--------+-------+-----------+
# | S   | a.u. | signal                    | Signal          | 1.0  | (0, 5) |       |           |
# | S0  | a.u. | signal scaling factor     | Signal          | 1.0  | (0, 5) |       | Q.MS1.010 |
# | tS  | sec  | signal time points        | Signal          | 0.0  |        |       |           |
# +-----+------+---------------------------+-----------------+------+--------+-------+-----------+
# | M   | A/cm | magnetization             | Electromagnetic | 1    | (0, 5) |       |           |
# | tM  | sec  | magnetization time points | Electromagnetic | 0.0  |        |       |           |
# +----------------------------------------------------------------------------------------------+


class RelaxToSignal(Module): 
    """Compute the MR signal from tissue relaxation rates.

    Chains two modules: :class:`Magnetization`, which computes the
    magnetization time course ``M`` for a given acquisition sequence, and
    :class:`Signal`, which converts ``M`` into the measured signal ``S``
    (magnitude and noise, triggering, calibration). The configurations of
    both modules are combined. ``M`` and ``tM`` are produced by the first
    stage and consumed by the second, so they are outputs of this module
    and not inputs.

    The tables below list *all* configurations, inputs and outputs. Which
    of them are active depends on the configuration. To list the ones that
    apply to a given instance, use its ``inputs()`` and ``outputs()``
    methods.

    Parameters
    ----------
    imap, omap, iomap, cmap : dict, optional
        Optional mappings for input, output, input and output, and
        configuration names (see :class:`Module`).
    **config
        Configuration options as listed under *Configurations*, for example
        ``sequence='2D-SPGR'`` or ``calibrate=True``. Options that are not
        specified take their default value.

    See Also
    --------
    Magnetization : First stage, relaxation rates to magnetization.
    Signal : Second stage, magnetization to signal.

    Notes
    -----
    .. rubric:: Configurations

    .. list-table::
       :header-rows: 1
       :widths: 12 50 14 24

       * - Key
         - Values
         - Default
         - Effect
       * - ``sequence``
         - ``2D-DE-EPI``, ``2D-GE-EPI``, ``2D-SE-EPI``, ``2D-SPGR``,
           ``2D-SPGR-SS``, ``2D-SR-SPGR``, ``3D-DE-EPI``, ``3D-GE-EPI``,
           ``3D-IR-SPGR``, ``3D-IR-SPGR-SS``, ``3D-IR-SS``, ``3D-PR-SPGR``,
           ``3D-PR-SPGR-SS``, ``3D-PR-SS``, ``3D-SE-EPI``, ``3D-SPGR``,
           ``3D-SPGR-SS``, ``3D-SR-SPGR``, ``3D-SR-SPGR-SS``, ``3D-SR-SS``,
           ``ZTE-3D-IR-SPGR-SS``, ``ZTE-3D-SPGR-SS``
         - ``3D-SPGR-SS``
         - Acquisition sequence.
       * - ``tof_corr``
         - ``False``, ``True``
         - ``False``
         - Time-of-flight correction (see :class:`Magnetization`).
       * - ``inflow``
         - ``inlet``, ``none``, ``pool``
         - ``none``
         - Treatment of inflow (see :class:`Magnetization`).
       * - ``magnitude``
         - ``False``, ``True``
         - ``True``
         - Return the magnitude signal with Rician noise (``True``) or the
           noise-free (x, y) signal (``False``).
       * - ``trigger``
         - ``False``, ``True``
         - ``False``
         - Keep only the time points in ``iStrig``.
       * - ``calibrate``
         - ``False``, ``True``
         - ``False``
         - Estimate ``S0`` from the calibration signal ``Scal`` instead of
           taking it as input.

    .. rubric:: Inputs

    Signal inputs:

    .. csv-table::
       :header: Key | Unit | Name | Default | Bounds | OSIPI | Used when
       :delim: |

       NSR | | noise-to-signal ratio | 0.0 | (0, 100000.0) | | magnitude=True
       S0 | a.u. | signal scaling factor | 1.0 | (0, 5) | Q.MS1.010 | calibrate=False
       Scal | a.u. | calibration signal | 1.0 | (0, 5) | Q.MS1.002 | calibrate=True
       iScal | | indices of calibration signal | 0 | | | calibrate=True
       iStrig | | indices of the signal trigger | None | | | trigger=True

    Sequence inputs:

    .. csv-table::
       :header: Key | Unit | Name | Default | Bounds
       :delim: |

       FA | deg | flip angle | 15 | (0, 180)
       Nk0 | | number of acquired phase lines to the center of k-space | 64 | (0, 1000)
       Nph | | number of acquired phase lines in k-space | 128 | (0, 1000)
       Nz | | number of slices in a multi-slice acquisition | 64 | (0, 1000)
       PA | deg | preparation Pulse Flip Angle | 90 | (0, 180)
       SA | deg | saturation Slab Flip Angle | 0 | (0, 180)
       TA | sec | acquisition time | 2.0 | (0, 30)
       TD | sec | prepulse delay | 0.05 | (0, 1)
       TE | sec | echo time | 0.001 | (0, 10)
       TE1 | sec | first echo time in a multi-echo sequence | 0.001 | (0, 1)
       TE2 | sec | second echo time in a multi-echo sequence | 0.005 | (0, 1)
       TP | sec | preparation delay | 0.05 | (0, 1)
       TR | sec | repetition time | 0.005 | (0, 1)
       iz | | slice number in a multi-slice acquisition | 0 | (0, 1000)
       tacq | sec | acquisition duration | 240 | (0, 10000.0)
       tstart | sec | start of the acquisition | 0 | (0, 10000.0)

    Electromagnetic inputs:

    .. csv-table::
       :header: Key | Unit | Name | Default | Bounds
       :delim: |

       B1corr | | B1-correction factor | 1 | (0, 5)
       Mzi | A/cm | longitudinal inlet magnetization | 1 | (0, 5)
       R1 | Hz | tissue R1 | 0.65 | (0, 5)
       R1i | Hz | inlet R1 | 0.65 | (0, 5)
       R2 | Hz | tissue R2 | 2.0 | (0, 5)
       R2s | Hz | tissue ``R2*`` | 20 | (0, 5)
       me | A cm2/mL | equilibrium magnetization | 1 | (0, 5)
       tMi | sec | inlet magnetization time points | 0.0 |
       tR | sec | relaxation rate time points | 0.0 |

    Physiological inputs:

    .. csv-table::
       :header: Key | Unit | Name | Default | Bounds
       :delim: |

       Fwi | mL/sec/cm3 | inflow in all water compartments | 0.02 | (0, 1)
       Kw | mL/sec/cm3 | water exchange matrix | 0 | (0, 1)
       TF | sec | inflow time | 0.5 | (0, 10)
       inlets | | water inlet compartments | (0,) |
       vw | mL/cm3 | water volume fraction | 1 | (0, 1)

    .. rubric:: Outputs

    .. csv-table::
       :header: Key | Unit | Name | Returned when
       :delim: |

       S | a.u. | signal | always
       tS | sec | signal time points | always
       S0 | a.u. | signal scaling factor | calibrate=True
       M | A/cm | magnetization | always
       tM | sec | magnetization time points | always

    Examples
    --------
    >>> import dcmri
    >>> model = dcmri.RelaxToSignal(sequence='2D-SPGR', calibrate=True)
    >>> inputs = model.inputs    # inputs needed for this configuration
    >>> outputs = model.outputs  # outputs returned for this configuration
    """
    _options = Magnetization._options | Signal._options
    _default_state = Magnetization._default_state | Signal._default_state

    def _init(self):
        self._magn = Magnetization() 
        self._signal = Signal()

    def _set(self, state:dict=None):
        self._magn.set(state)
        self._signal.set(state)
        
    def _inputs(self) -> set:
        inputs = self._magn.inputs
        inputs |= self._signal.inputs
        inputs -= (self._magn.outputs - self._magn.inputs)
        return inputs 
   
    def _outputs(self) -> set:
        outputs = self._magn.outputs
        outputs |= self._signal.outputs
        return outputs

    def _run(self, p: dict=None) -> dict:
        p |= self._magn.run(p)
        p |= self._signal.run(p)
        return p

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nc=2, nt=5):
        n_channels = sequence_channels(self._state['sequence'])
        p = self._default_data()
        p |= self._magn._dummy_data(nc, nt)
        p |= self._signal._dummy_data(nt, n_channels)
        return p


# +--------------------------------------------------------------------------------------------------+
# |                                ConcToSignal - all configs (n = 9)                                |
# +----------------+--------------------------------------------------------------------+------------+
# | Key            | Values                                                             | Default    |
# +----------------+--------------------------------------------------------------------+------------+
# | t1_relaxation  | lin                                                                | lin        |
# | t2_relaxation  | lin                                                                | None       |
# | t2s_relaxation | leakage, lin, quad                                                 | lin        |
# | inflow         | inlet, none, pool                                                  | none       |
# | sequence       | 2D-DE-EPI, 2D-GE-EPI, 2D-SE-EPI, 2D-SPGR, 2D-SPGR-SS, 2D-SR-SPGR,  | 3D-SPGR-SS |
# |                | 3D-DE-EPI, 3D-GE-EPI, 3D-IR-SPGR, 3D-IR-SPGR-SS, 3D-IR-SS,         |            |
# |                | 3D-PR-SPGR, 3D-PR-SPGR-SS, 3D-PR-SS, 3D-SE-EPI, 3D-SPGR,           |            |
# |                | 3D-SPGR-SS, 3D-SR-SPGR, 3D-SR-SPGR-SS, 3D-SR-SS,                   |            |
# |                | ZTE-3D-IR-SPGR-SS, ZTE-3D-SPGR-SS                                  |            |
# | tof_corr       | False, True                                                        | False      |
# | magnitude      | False, True                                                        | True       |
# | trigger        | False, True                                                        | False      |
# | calibrate      | False, True                                                        | False      |
# +--------------------------------------------------------------------------------------------------+

# +-------------------------------------------------------------------------------------------------------------------------------------------------------+
# |                                                           ConcToSignal - all inputs (n = 46)                                                          |
# +--------+------------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | Key    | Unit       | Name                                                              | Group           | Init  | Bounds        | DICOM | OSIPI     |
# +--------+------------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | C      | mmol/cm3   | tissue concentration                                              | Indicator       | 0.005 | (0, 1)        |       |           |
# | ci     | mmol/mL    | inlet concentration                                               | Indicator       | 0.005 |               |       |           |
# | tC     | sec        | concentration time points                                         | Indicator       | 0.0   |               |       |           |
# +--------+------------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | NSR    |            | noise-to-signal ratio                                             | Signal          | 0.0   | (0, 100000.0) |       |           |
# | S0     | a.u.       | signal scaling factor                                             | Signal          | 1.0   | (0, 5)        |       | Q.MS1.010 |
# | Scal   | a.u.       | calibration signal                                                | Signal          | 1.0   | (0, 5)        |       | Q.MS1.002 |
# | iScal  |            | indices of calibration signal                                     | Signal          | 0     |               |       |           |
# | iStrig |            | indices of the signal trigger                                     | Signal          | None  |               |       |           |
# +--------+------------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | FA     | deg        | flip angle                                                        | Sequence        | 15    | (0, 180)      |       |           |
# | Nk0    |            | number of acquired phase lines to the center of k-space           | Sequence        | 64    | (0, 1000)     |       |           |
# | Nph    |            | number of acquired phase lines in k-space                         | Sequence        | 128   | (0, 1000)     |       |           |
# | Nz     |            | number of slices in a multi-slice acquisition                     | Sequence        | 64    | (0, 1000)     |       |           |
# | PA     | deg        | preparation Pulse Flip Angle                                      | Sequence        | 90    | (0, 180)      |       |           |
# | SA     | deg        | saturation Slab Flip Angle                                        | Sequence        | 0     | (0, 180)      |       |           |
# | TA     | sec        | acquisition time                                                  | Sequence        | 2.0   | (0, 30)       |       |           |
# | TD     | sec        | prepulse delay                                                    | Sequence        | 0.05  | (0, 1)        |       |           |
# | TE     | sec        | echo time                                                         | Sequence        | 0.001 | (0, 10)       |       |           |
# | TE1    | sec        | first echo time in a multi-echo sequence                          | Sequence        | 0.001 | (0, 1)        |       |           |
# | TE2    | sec        | second echo time in a multi-echo sequence                         | Sequence        | 0.005 | (0, 1)        |       |           |
# | TP     | sec        | preparation delay                                                 | Sequence        | 0.05  | (0, 1)        |       |           |
# | TR     | sec        | repetition time                                                   | Sequence        | 0.005 | (0, 1)        |       |           |
# | iz     |            | slice number in a multi-slice acquisition                         | Sequence        | 0     | (0, 1000)     |       |           |
# | tacq   | sec        | acquisition duration                                              | Sequence        | 240   | (0, 10000.0)  |       |           |
# | tstart | sec        | start of the acquisition                                          | Sequence        | 0     | (0, 10000.0)  |       |           |
# +--------+------------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | B1corr |            | B1-correction factor                                              | Electromagnetic | 1     | (0, 5)        |       |           |
# | Mzi    | A/cm       | longitudinal inlet magnetization                                  | Electromagnetic | 1     | (0, 5)        |       |           |
# | R1b    | Hz         | precontrast tissue R1                                             | Electromagnetic | 0.65  | (0, 5)        |       |           |
# | R1ib   | Hz         | precontrast inlet R1                                              | Electromagnetic | 0.65  | (0, 5)        |       |           |
# | R2b    | Hz         | precontrast tissue R2                                             | Electromagnetic | 20    | (0, 100)      |       |           |
# | R2sb   | Hz         | precontrast tissue R2*                                            | Electromagnetic | 20    | (0, 100)      |       |           |
# | me     | A cm2/mL   | equilibrium magnetization                                         | Electromagnetic | 1     | (0, 5)        |       |           |
# | r1     | Hz/M       | longitudinal contrast agent relaxivity                            | Electromagnetic | 3500  | (0, 10000.0)  |       |           |
# | r1i    | Hz/M       | inlet longitudinal contrast agent relaxivity                      | Electromagnetic | 3500  | (0, 10000.0)  |       |           |
# | r2     | Hz/M       | transverse contrast agent relaxivity                              | Electromagnetic | 4000  | (0, 10000.0)  |       |           |
# | r2s    | Hz/M       | transverse contrast agent relaxivity                              | Electromagnetic | 20000 | (0, 100000.0) |       |           |
# | r2se   | Hz/M       | extravascular, extracellular transverse contrast agent relaxivity | Electromagnetic | 20000 | (0, 100000.0) |       |           |
# | r2sq   | Hz/M^2     | quadratic transverse contrast agent relaxivity                    | Electromagnetic | 1000  | (0, 10000.0)  |       |           |
# | r2sv   | Hz/M       | vascular transverse contrast agent relaxivity                     | Electromagnetic | 20000 | (0, 100000.0) |       |           |
# | tMi    | sec        | inlet magnetization time points                                   | Electromagnetic | 0.0   |               |       |           |
# +--------+------------+-------------------------------------------------------------------+-----------------+-------+---------------+-------+-----------+
# | Fwi    | mL/sec/cm3 | inflow in all water compartments                                  | Physiological   | 0.02  | (0, 1)        |       |           |
# | Kw     | mL/sec/cm3 | water exchange matrix                                             | Physiological   | 0     | (0, 1)        |       |           |
# | RM     |            | relaxivity mapping                                                | Physiological   |       |               |       |           |
# | TF     | sec        | inflow time                                                       | Physiological   | 0.5   | (0, 10)       |       |           |
# | inlets |            | water inlet compartments                                          | Physiological   | (0,)  |               |       |           |
# | v      | mL/cm3     | volume fraction                                                   | Physiological   | 1     | (0, 1)        |       |           |
# | vw     | mL/cm3     | water volume fraction                                             | Physiological   | 1     | (0, 1)        |       |           |
# +-------------------------------------------------------------------------------------------------------------------------------------------------------+

# +------------------------------------------------------------------------------------------------+
# |                              ConcToSignal - all outputs (n = 10)                               |
# +-----+------+-----------------------------+-----------------+------+--------+-------+-----------+
# | Key | Unit | Name                        | Group           | Init | Bounds | DICOM | OSIPI     |
# +-----+------+-----------------------------+-----------------+------+--------+-------+-----------+
# | S   | a.u. | signal                      | Signal          | 1.0  | (0, 5) |       |           |
# | S0  | a.u. | signal scaling factor       | Signal          | 1.0  | (0, 5) |       | Q.MS1.010 |
# | tS  | sec  | signal time points          | Signal          | 0.0  |        |       |           |
# +-----+------+-----------------------------+-----------------+------+--------+-------+-----------+
# | M   | A/cm | magnetization               | Electromagnetic | 1    | (0, 5) |       |           |
# | R1  | Hz   | tissue R1                   | Electromagnetic | 0.65 | (0, 5) |       |           |
# | R1i | Hz   | inlet R1                    | Electromagnetic | 0.65 | (0, 5) |       |           |
# | R2  | Hz   | tissue R2                   | Electromagnetic | 2.0  | (0, 5) |       |           |
# | R2s | Hz   | tissue R2*                  | Electromagnetic | 20   | (0, 5) |       |           |
# | tM  | sec  | magnetization time points   | Electromagnetic | 0.0  |        |       |           |
# | tR  | sec  | relaxation rate time points | Electromagnetic | 0.0  |        |       |           |
# +------------------------------------------------------------------------------------------------+

conc_to_relax_options = {}
for k, v in ConcToRelax._options.items():
    conc_to_relax_options[k] = {x for x in v if x is not None}

class ConcToSignal(Module): 
    _options = conc_to_relax_options | RelaxToSignal._options 
    _default_state = ConcToRelax._default_state | RelaxToSignal._default_state

    def _init(self):
        self._conc_to_relax = ConcToRelax()
        self._relax_to_signal = RelaxToSignal()

    def _set(self, state:dict=None):
        # Avoid computing irrelevant weightings
        props = get_sequence('tissue_params', state['sequence'])
        if 'R1' not in props:
            if state['t1_relaxation'] is not None:
                state = state | {'t1_relaxation': None}
        if 'R2' not in props:
            if state['t2_relaxation'] is not None:
                state = state | {'t2_relaxation': None}            
        if 'R2s' not in props:
            if state['t2s_relaxation'] is not None:
                state = state | {'t2s_relaxation': None}

        # Only t1_relaxation in current inflow models
        if 'R1' not in props:
            state = state | {'inflow': 'none'}

        self._conc_to_relax.set(state)
        self._relax_to_signal.set(state)
        
    def _inputs(self) -> set:
        inputs = {'tC'}
        inputs |= self._conc_to_relax.inputs
        inputs |= self._relax_to_signal.inputs
        inputs -= (self._conc_to_relax.outputs - self._conc_to_relax.inputs)
        inputs -= (self._relax_to_signal.outputs - self._relax_to_signal.inputs)
        inputs -= {'tR'}
        return inputs 
   
    def _outputs(self) -> set:
        outputs = {'tR'}
        outputs |= self._conc_to_relax.outputs 
        outputs |= self._relax_to_signal.outputs
        return outputs

    def _run(self, p: dict=None) -> dict:
        p['tR'] = p['tC']
        p |= self._conc_to_relax.run(p)
        p |= self._relax_to_signal.run(p)
        return p

    def _default_data(self):
        return quantity_data(self._inputs())

    def _dummy_data(self, nc=2, nt=5):
        p = self._default_data()
        p |= self._conc_to_relax._dummy_data(nc, nt)
        p |= self._relax_to_signal._dummy_data(nc, nt)
        return p
