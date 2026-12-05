## R6 – Results

Final learned parameters (converged, tol = 0.001, final log-likelihood ≈ -9880.02):

*π* = [≈0, 1.0, ≈0]

*P*
| From \ To | S0_Idle | S1_Normal | S2_Peak |
|---|---|---|---|
| S0_Idle | 0.959 | 0.041 | 0.0006 |
| S1_Normal | 0.042 | 0.933 | 0.025 |
| S2_Peak | 0.0002 | 0.025 | 0.974 |

*E*
| State | Low | Medium | High |
|---|---|---|---|
| S0_Idle | 0.991 | 0.009 | ≈0 |
| S1_Normal | 0.003 | 0.994 | 0.004 |
| S2_Peak | ≈0 | 0.005 | 0.995 |

*Interpretation*
- S0_Idle emits Low consumption, S1_Normal emits Medium, S2_Peak emits High.
- All states are highly persistent (diagonal 0.93–0.97); expected dwell time ≈ 24, 15 and 39 steps for Idle, Normal and Peak.
- Transitions are gradual: Idle and Peak almost never switch directly, they pass through Normal.
- π shows the sequence starts in Normal.
- Each hidden state is dominated by one observation level, which gives a clear interpretation of the states.