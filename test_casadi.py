
import casadi as ca
import numpy as np

def test_casadi():
    opti = ca.Opti()
    N_s = 1
    H = 96
    p = opti.variable(N_s, H)
    opti.minimize(ca.sumsqr(p))
    opti.solver('ipopt', {'print_time':0, 'ipopt.print_level':0})
    sol = opti.solve()
    
    pval = sol.value(p)
    print(f"Type: {type(pval)}")
    print(f"Shape: {pval.shape}")
    
    p_mean = np.array(pval).mean(axis=0)
    print(f"Mean Shape: {p_mean.shape}")
    
    try:
        print(f"Index 0: {p_mean[0]}")
    except Exception as e:
        print(f"Error indexing p_mean: {e}")

if __name__ == "__main__":
    test_casadi()
