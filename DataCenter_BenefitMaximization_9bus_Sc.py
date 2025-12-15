# DataCenter_BenefitMaximization_9bus_Script.py

from amplpy import AMPL
import pandas as pd


def build_and_solve():
    # ------------------------------------------------------------
    # 1. Initialize AMPL and set license + solver
    # ------------------------------------------------------------
    ampl = AMPL()

    # Use your AMPL Cloud license UUID (optional if modules license is used)
    ampl.setOption("license_uuid", "649990e4-35d3-48c9-b552-5646c190a482")

    # In Docker, pathampl will be at /app/pathampl (make sure Dockerfile COPYs it there)
    ampl.setOption("solver", "/app/pathampl")

    # ------------------------------------------------------------
    # 2. AMPL MODEL (full model)
    # ------------------------------------------------------------
    ampl.eval("""
reset;

####################################################
# Sets
####################################################
set I;                       # set of all buses
set J;                       # set of all buses
set Bus;
set Ik within I;             # set of buses with hyperscale data center
set Ix within I;             # set of buses with modular data centers
set T;                       # set of time periods
set P;                       # set of all generating units
set H{I} within P;           # set of existing plants at node I
set BB := 1 .. 100 by 1 ordered;
set B{T} within BB;          # set of batches per time period
set K;                       # set of lines

####################################################
# Parameters
####################################################
param nu;                                        # coefficient transforming MWh to GPU-hour
param P0{i in I diff (Ix union Ik)};             # vertical intercept of demand
param Q0{i in I diff (Ix union Ik)};             # horizontal intercept of demand
param delta;                                     # weight of cost in hyperscale data center
param delay{Ix} default 0;                       # delay at each location i
param q{t in T, b in B[t]};                      # energy of each batch b at time t
param rt{t in T, b in B[t]};                     # response time of batch b
param C{Ix};                                     # capacity of each modular data center
param g_ppa{t in T, i in Ix};                    # contracted energy at location i and time t
param e{i in I, h in H[i]};                      # CO2 emission rate of unit h at location i
param threshold;                                 # latency threshold
set Ib{t in T, b in B[t]};                       # eligible buses with MDCs per (t,b)
param W{T};                                      # block width in hours
param Tcap{K} default 0;                         # transmission capacity of each line
param Pmax{P};
param Pmin{P};
param Rampagc{P};
param Ramp10{P};
param Ramp30{P};
param C2{P};
param C1{P};
param C0{P};
param Te{P};
param NOx{P};
param CO2{P};
param CH4{P};
param N2O{P};
param SO2{P};
param PM25{P};
param load{T, I} default 0;                      # load at location i and time t
param PTDF{K, I} default 0;                      # power transfer distribution factor
param t_fix;                                     # single period to solve
param CapS{T};
param CapW{T};

####################################################
# Variables
####################################################
var g{t in T, i in I, h in H[i], j in J} >= 0;          # generation of unit h at i to j
var p{t in T, j in J, h in H[j], i in Ix} >= 0;         # power withdrawal by MDCs
var d{t in T, i in I, h in H[i], j in (I diff (Ix union Ik))} >= 0; # conventional demand
var ks{t in T, b in B[t], i in Ik, j in Ib[t,b]} >= 0;  # HS outsourcing decision
var kr{t in T, b in B[t], i in Ik, j in Ib[t,b]} >= 0;  # MDC decision
var l{t in T, j in J, h in H[j], i in Ik, b in B[t]} >= 0; # local work at HS
var y{t in T, i in I};                                  # net injection/withdrawal
var s{t in T, i in Ix} >= 0;                            # spillover

####################################################
# Dual Variables of the Producer's Problem
####################################################
var lambda{t in T, i in I, h in H[i]};                  # dual of generation capacity

####################################################
# Dual Variables of inequality constraints in the ISO's problem
####################################################
var miu1{t in T, k in K} >= 0;                          # dual of lower flow bound
var miu2{t in T, k in K} >= 0;                          # dual of upper flow bound
var gamma{t in T};                                      # dual of net injection constraint

####################################################
# Dual Variables of the modular data center's problem
####################################################
var eta{t in T, i in Ix};
var rho{t in T, i in Ix} >= 0;
var vi{t in T, i in Ix} >= 0;

####################################################
# Dual Variables of the hyperscale data center's problem
####################################################
var psi{t in T, i in Ik, b in B[t]};

####################################################
# Market Clearing Conditions Variables
####################################################
var alpha{t in T, b in B[t], i in Ik, j in Ib[t,b]};
var theta_k{t in T, i in I, h in H[i], j in Ik};
var theta_x{t in T, i in I, h in H[i], j in Ix};
var theta_d{t in T, i in I, h in H[i], j in I diff (Ix union Ik)};
var omega{t in T, i in I};

####################################################
# Defined Variables
####################################################
var flow {t in T, k in K} = sum {i in I} (PTDF[k,i]*y[t,i]);
var mc{t in T, i in I, h in H[i]} =
    C1[h] + 2*C2[h]*(sum{j in J} g[t,i,h,j]);          # marginal cost

####################################################
# Complementarity Conditions for the Conventional Consumer
####################################################
subject to demand_constraint{i in I, h in H[i], j in (I diff (Ix union Ik))}:
    0 <= d[t_fix,i,h,j]
    complements
    -P0[j] + (P0[j]/Q0[j])*(sum{ii in I, hi in H[ii]} d[t_fix,ii,hi,j])
    + theta_d[t_fix,i,h,j] >= 0;

####################################################
# Complementarity Conditions for the Producer
####################################################
subject to generation1_constraint{i in I, h in H[i], j in J}:
    0 <= g[t_fix,i,h,j]
    complements
      -(if j in Ik then theta_k[t_fix,i,h,j])
      - (if j in Ix then theta_x[t_fix,i,h,j])
      - (if j in (I diff (Ix union Ik)) then theta_d[t_fix,i,h,j])
      + omega[t_fix,j] - omega[t_fix,i]
      + mc[t_fix,i,h] + lambda[t_fix,i,h] >= 0;

subject to generation2_constraint{i in I, h in H[i]}:
    0 <= lambda[t_fix,i,h]
    complements
      Pmax[h] - sum{j in J} g[t_fix,i,h,j] >= 0;

####################################################
# Complementarity Conditions for the ISO
####################################################
subject to ISO_constraint{i in I}:
    omega[t_fix,i] + sum{k in K} (PTDF[k,i]*(miu1[t_fix,k] - miu2[t_fix,k]))
    + gamma[t_fix] = 0;

subject to netinj_constraint:
    sum{i in I} y[t_fix,i] = 0;

subject to flow_lower_constraint{k in K}:
    0 <= miu1[t_fix,k]
    complements
      -flow[t_fix,k] - Tcap[k] <= 0;

subject to flow_upper_constraint{k in K}:
    0 <= miu2[t_fix,k]
    complements
      flow[t_fix,k] - Tcap[k] <= 0;

####################################################
# Complementarity Conditions for the Modular Data Centers
####################################################
subject to MDC1_constraint{i in I, h in H[i], j in Ix}:
    0 <= p[t_fix,i,h,j]
    complements
      -theta_x[t_fix,i,h,j] + eta[t_fix,j] <= 0;

subject to MDC2_constraint{b in B[t_fix], i in Ik, j in Ib[t_fix,b]}:
    0 <= kr[t_fix,b,i,j]
    complements
      alpha[t_fix,b,i,j]*nu - eta[t_fix,j] - rho[t_fix,j] <= 0;

subject to MDC3_constraint{j in Ix}:
    0 <= rho[t_fix,j]
    complements
      sum{i in Ik, b in B[t_fix]: rt[t_fix,b] + delay[j] <= threshold} kr[t_fix,b,i,j]
      - C[j] <= 0;

subject to spillover2_constraint{i in Ix}:
    0 <= vi[t_fix,i]
    complements
      s[t_fix,i] - g_ppa[t_fix,i] <= 0;

subject to spillover_constraint{i in Ix}:
    0 <= s[t_fix,i]
    complements
      -eta[t_fix,i] - vi[t_fix,i] <= 0;

subject to MDC4_constraint{j in Ix}:
    sum{i in Ik, b in B[t_fix]: rt[t_fix,b] + delay[j] <= threshold} kr[t_fix,b,i,j]
    - sum{i in I, h in H[i]} p[t_fix,i,h,j]
    + s[t_fix,j] - g_ppa[t_fix,j] = 0;

####################################################
# Complementarity Conditions for the Hyperscale Data Center
####################################################
subject to HDC1_constraint{b in B[t_fix], i in Ik, j in Ib[t_fix,b]}:
    0 <= ks[t_fix,b,i,j]
    complements
      -delta*alpha[t_fix,b,i,j]*nu - psi[t_fix,i,b] <= 0;

subject to HDC2_constraint{j in J, h in H[j], i in Ik, b in B[t_fix]}:
    0 <= l[t_fix,j,h,i,b]
    complements
      -delta*theta_k[t_fix,j,h,i] - (1-delta)*e[j,h]
      - psi[t_fix,i,b] <= 0;

subject to HDC3_constraint{i in Ik, b in B[t_fix]}:
    sum{j in Ib[t_fix,b]} ks[t_fix,b,i,j]
    + sum{j in J, h in H[j]} l[t_fix,j,h,i,b]
    - q[t_fix,b] = 0;

####################################################
# Market Clearing Conditions
####################################################
subject to Market_Clearing1_constraint{b in B[t_fix], i in Ik, j in Ib[t_fix,b]}:
    ks[t_fix,b,i,j] - kr[t_fix,b,i,j] = 0;

subject to Market_Clearing2_constraint{i in I, h in H[i], j in I diff (Ix union Ik)}:
    d[t_fix,i,h,j] - g[t_fix,i,h,j] = 0;

subject to Market_Clearing3_constraint{i in I, h in H[i], j in Ix}:
    p[t_fix,i,h,j] - g[t_fix,i,h,j] = 0;

subject to Market_Clearing4_constraint{i in I, h in H[i], j in Ik}:
    sum{b in B[t_fix]} l[t_fix,i,h,j,b] - g[t_fix,i,h,j] = 0;

subject to Market_Clearing5_constraint{i in I}:
    y[t_fix,i] = sum{ii in I, h in H[ii]} g[t_fix,ii,h,i]
                 - sum{h in H[i], j in J} g[t_fix,i,h,j];
""")

    # ------------------------------------------------------------
    # 3. Populate sets
    # ------------------------------------------------------------
    ampl.getSet('I').setValues([1, 2, 3, 4, 5, 6, 7, 8, 9, 55, 77, 99])
    ampl.getSet('J').setValues([1, 2, 3, 4, 5, 6, 7, 8, 9, 55, 77, 99])
    ampl.getSet('Ix').setValues([55, 77, 99])
    ampl.getSet('Ik').setValues([1])
    ampl.getSet('T').setValues([1])
    ampl.getSet('P').setValues(['a', 'b', 'c'])
    ampl.getSet('K').setValues([14, 45, 56, 36, 67, 78, 82, 89, 94, 555, 777, 999])

    # B[t]
    B = ampl.getSet('B')
    B.setValues({1: {1, 2, 3, 4, 5}})

    # H{i} (units at buses)
    H = ampl.getSet('H')
    H.setValues({
        1: ['a'],
        2: ['b'],
        3: ['c'],
        4: [],
        5: [],
        6: [],
        7: [],
        8: [],
        9: [],
        55: [],
        77: [],
        99: []
    })

    # ------------------------------------------------------------
    # 4. Parameters (test instance)
    # ------------------------------------------------------------
    ampl.getParameter('nu').set(98)
    ampl.getParameter('threshold').set(1000)

    ampl.getParameter('P0').setValues({
        2: 1058.66, 3: 1058.66, 4: 1058.66, 5: 1058.66,
        6: 1058.66, 7: 1058.66, 8: 1058.66, 9: 1058.66
    })

    ampl.getParameter('Q0').setValues({
        2: 23.87, 3: 103.62, 4: 52.58, 5: 8.36,
        6: 12.32, 7: 1e-6, 8: 1e-6, 9: 32.45
    })

    # Generator cost / limits
    df_params = pd.DataFrame({
        "index": ["a", "b", "c"],
        "Pmax": [250, 300, 270],
        "C2": [1.0, 0.5, 0.7],
        "C1": [0.5, 0.5, 0.5],
        "C0": [1.0, 1.0, 1.0],
    })
    for col in ["Pmax", "C2", "C1", "C0"]:
        ampl.getParameter(col).setValues(
            dict(zip(df_params["index"], df_params[col]))
        )

    ampl.getParameter('e').setValues({
        (1, 'a'): 5,
        (2, 'b'): 60,
        (3, 'c'): 50
    })
    ampl.getParameter('Te').setValues({'a': 5, 'b': 60, 'c': 50})

    ampl.getParameter('C').setValues({55: 8, 77: 6, 99: 4})
    ampl.getParameter('g_ppa').setValues({(1, 55): 2, (1, 77): 2, (1, 99): 0})

    # Batch data (q, rt)
    df_batch = pd.DataFrame({
        "index": [(1, 1), (1, 2), (1, 3), (1, 4), (1, 5)],
        "q": [5, 4, 6, 6, 3],
        "rt": [5, 30, 22, 27, 24]
    })
    for col in ["q", "rt"]:
        ampl.getParameter(col).setValues(
            dict(zip(df_batch["index"], df_batch[col]))
        )

    # Transmission capacities
    ampl.getParameter('Tcap').setValues({
        14: 250,
        45: 250,
        56: 150,
        36: 300,
        67: 150,
        78: 250,
        82: 250,
        89: 150,
        94: 250,
        555: 100000,
        777: 100000,
        999: 100000
    })

    # PTDF matrix
    cols = [1, 2, 3, 4, 5, 6, 7, 8, 9, 55, 77, 99]
    rows = [14, 45, 56, 36, 67, 78, 82, 89, 94, 555, 777, 999]

    PTDF_values = [
        [0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
        [0, -0.361339600470036, -0.615158636897768, 0,
         -0.864864864864865, -0.615158636897768, -0.467097532314925,
         -0.361339600470036, -0.124853113983549,
         -0.864864864864865, -0.467097532314925, -0.124853113983549],
        [0, -0.361339600470037, -0.615158636897769, 0,
         0.135135135135134, -0.615158636897769, -0.467097532314925,
         -0.361339600470037, -0.124853113983549,
         0.135135135135134, -0.467097532314925, -0.124853113983549],
        [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, -0.361339600470036, 0.384841363102232, 0,
         0.135135135135135, 0.384841363102232, -0.467097532314924,
         -0.361339600470036, -0.124853113983549,
         0.135135135135135, -0.467097532314924, -0.124853113983549],
        [0, -0.361339600470034, 0.384841363102234, 0,
         0.135135135135136, 0.384841363102234, 0.532902467685077,
         -0.361339600470034, -0.124853113983548,
         0.135135135135136, 0.532902467685077, -0.124853113983548],
        [0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0.638660399529966, 0.384841363102234, 0,
         0.135135135135136, 0.384841363102234, 0.532902467685078,
         0.638660399529966, -0.124853113983548,
         0.135135135135136, 0.532902467685078, -0.124853113983548],
        [0, 0.638660399529965, 0.384841363102233, 0,
         0.135135135135135, 0.384841363102233, 0.532902467685077,
         0.638660399529965, 0.875146886016451,
         0.135135135135135, 0.532902467685077, 0.875146886016451],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1]
    ]

    PTDF_dict = {}
    for i_row, row_key in enumerate(rows):
        for j_col, col_key in enumerate(cols):
            PTDF_dict[(row_key, col_key)] = PTDF_values[i_row][j_col]
    ampl.getParameter('PTDF').setValues(PTDF_dict)

    # ------------------------------------------------------------
    # 5. Define Ib[t,b] sets in AMPL using rt, delay, threshold
    # ------------------------------------------------------------
    ampl.eval("""
let {t in T, b in B[t]} Ib[t,b] :=
    setof {i in Ix: rt[t,b] + delay[i] <= threshold} i;
""")

    # ------------------------------------------------------------
    # 6. Solve loop
    # ------------------------------------------------------------
    ampl.getParameter('t_fix').set(1)

    for kk in [0.001]:
        delta_value = kk * 0.1
        ampl.getParameter('delta').set(delta_value)

        print(f"Solving with delta = {delta_value}")
        ampl.solve()

        try:
            print("Solve result =", ampl.get_value("solve_result"))
            print("Solve message =", ampl.get_value("solve_message"))
        except Exception:
            # Some solver/AMPL combos may not define these
            pass

        # Example: print some variable values (optional)
        try:
            g_vals = ampl.getVariable("g").getValues().toPandas()
            print("Sample g rows:")
            print(g_vals.head())
        except Exception:
            print("Could not retrieve g values.")


if __name__ == "__main__":
    build_and_solve()
