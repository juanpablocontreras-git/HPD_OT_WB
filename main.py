import pickle
import libOT
import libWB

folder = "experiments_data/"

N = 50

# ######### Random
name_exp = "random" + str(N)
with open('OTrandom50.pkl', 'rb') as data:  # Python 3: open(..., 'rb')
    N, C, mu, nu = pickle.load(data)

niter = 10000
tic = 100
eps = 0.0001
Tlim = 3600

# True optimum
X_opt, val_opt, time, feas_error = libOT.true_optimum(C, mu, nu)
print("True Optimum", val_opt)

# HPD
val, error, time, gap, proj_val, matop = libOT.HPD(C, mu, nu, niter, tic, eps, False, 0, Tlim)
print("HPD value", val[-1])
