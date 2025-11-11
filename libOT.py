"""
Updated on Jun 2021
@author: Juan Pablo Contreras

Methods for Optimal Transport
HPD: non-regularized Hybrid Primal Dual
regHPD: regularized Hybrid Primal Dual
HPD_ls: non-regularized Hybrid Primal Dual with linesearch
regHPD_ls: regularized Hybrid Primal Dual with linesearch


From the literature:
Sinkhorn
AGD: Accelerated Gradient Descent with backtracking
MD: Mirror descent
"""

import numpy as np
import torch
import datetime
import ot


# torch.set_default_tensor_type(torch.DoubleTensor)


#########################################################################
############# Auxiliar functions  ###############################
########################################################################

def write(name, val, error, time, gap, proj_val, matop, X=[0, 0]):
    file = open(name, "w")
    m = len(val)
    file.write(str(m) + "\n")
    for i in range(m):
        file.write(str(val[i]) + "\n")
    for i in range(m):
        file.write(str(error[i]) + "\n")
    for i in range(m):
        file.write(str(time[i]) + "\n")
    for i in range(m):
        file.write(str(gap[i]) + "\n")
    for i in range(m):
        file.write(str(proj_val[i]) + "\n")
    for i in range(m):
        file.write(str(matop[i]) + "\n")
    n = len(X)
    if n > 2:
        for i in range(n):
            for j in range(n):
                file.write(str(X[i][j].item()) + "\n")
    file.close()


def Round(B, mu, nu):
    B = B.float()
    N = len(B)
    X = torch.min(mu / torch.sum(B, axis=1), torch.ones(N))
    B = X[:, None] * B
    Y = torch.min(nu / torch.sum(B, axis=0), torch.ones(N))
    B = B * Y[None, :]
    error_mu = mu - torch.sum(B, axis=1)
    error_nu = nu - torch.sum(B, axis=0)
    return B + error_mu[:, None] * error_nu[None, :] / torch.sum(torch.abs(error_mu))


# single version
def proxentropy(X, p, delta):  # needs delta < 1/2 (typically small)
    nit = 0
    n = len(X)
    X_delta = (1 - delta) * X + delta / n / n
    # X_delta = X
    Z = X_delta * torch.exp(-p)
    s = sold = 1
    while abs(s - sold) > 1e-6:
        boo = Z > s * delta / n / n
        sold = s + 0
        s = torch.sum(Z[boo]) / (1 - delta + delta / n / n * boo.sum())
        nit = nit + 1
    X_out = torch.clamp(Z / s, min=delta / n / n)  # here normally X_out
    return (X_out - delta / n / n) / (1 - delta), nit


#########################################################################
############# True Optimum with Python OT  ##############################
#########################################################################
def true_optimum(C, mu, nu):
    C = C.cpu().detach().numpy()
    mu = mu.cpu().detach().numpy()
    nu = nu.cpu().detach().numpy()
    st = datetime.datetime.now()
    X = ot.emd(mu, nu, C, numItermax=1e+9)
    val = np.sum(C * X)
    end = datetime.datetime.now()
    time = (end - st).total_seconds() * 1000
    feas_error = np.sum(abs(mu - X.sum(1))) + np.sum(abs(nu - X.sum(0)))
    print('val', val, 'time(s)', time / 1000, 'L1error', feas_error)
    return X, val, time, feas_error


#########################################################################
############# Hybrid Primal Dual ########################################
#########################################################################

def HPD(C, mu, nu, niter, tic, eps, Fixed_marginal=True, delta=0, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    N = len(C)
    u = torch.zeros(N)
    v = u.clone()
    u_ = u.clone()
    v_ = v.clone()
    if delta > 0:
        X = torch.zeros((N, N))
        Fixed_marginal = False
    else:
        # X = torch.ones((N,N))/N/N    ## two possible initializations
        X = mu[:, None] * nu[None, :]
    Xe = X.clone()
    ue = u.clone()
    ve = v.clone()
    lbda = torch.max(C) / 2
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    ## initialization
    sigma = np.sqrt(2 * np.log(N)) / np.sqrt(N) / L / lbda
    tau = 1 / (sigma * L * L)
    theta = 1
    it = time = matop = 0
    print("Starting (non-regularized) Hybrid Primal Dual")
    while it <= niter:
        ## check current solution
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = torch.sum(Xe * C)
            if Fixed_marginal:
                feas_error = torch.sum(torch.abs(nu - torch.sum(Xe, axis=0)))
                denergy = torch.sum(ve * nu) + torch.sum(mu * (torch.min(C - ve[None, :], axis=1)[0]))
            else:
                feas_error = (torch.sum(torch.abs(mu - torch.sum(Xe, axis=1)))
                              + torch.sum(torch.abs(nu - torch.sum(Xe, axis=0))))
                denergy = torch.sum(ue * mu + ve * nu) + torch.min(C - ue[:, None] - ve[None, :])
            Xe_feas = Round(Xe, mu, nu)
            proj_val = torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            TIME.append(time)
            gap = val + lbda * feas_error - denergy
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or it == niter:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        ## main iteration
        st = datetime.datetime.now()
        ## update X
        if delta > 0:
            X, nit = proxentropy(X, sigma * (C - u_[:, None] - v_[None, :]), delta)
        else:
            X = X * torch.exp(-sigma * (C - u_[:, None] - v_[None, :]))
        if Fixed_marginal:
            X = (mu[:, None] * X) / torch.sum(X, axis=1, keepdim=True)
        X = X / torch.sum(X)
        matop += 1
        ## update u,v
        if not Fixed_marginal:
            u_old = u.clone()
            u = torch.clamp(u + tau * (mu - torch.sum(X, axis=1)), min=-lbda, max=lbda)
            u_ = u + theta * (u - u_old)
        v_old = v.clone()
        v = torch.clamp(v + tau * (nu - torch.sum(X, axis=0)), min=-lbda, max=lbda)
        v_ = v + theta * (v - v_old)
        ## ergodic average
        Xe = (it * Xe + X) / (it + 1)
        ue = (it * ue + u) / (it + 1)
        ve = (it * ve + v) / (it + 1)
        it += 1
        end = datetime.datetime.now()
        time += (end - st).total_seconds() * 1000


def regHPD(C, mu, nu, niter, tic, eps, Fixed_marginal=True, delta=0, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    N = len(C)
    u = torch.zeros(N)
    v = u.clone()
    u_ = u.clone()
    v_ = v.clone()
    if delta > 0:
        X = torch.zeros((N, N))
        Fixed_marginal = False
    else:
        # X = torch.ones((N,N))/N/N
        X = mu[:, None] * nu[None, :]
    Xe = X.clone()
    ue = u.clone()
    ve = v.clone()
    lbda = torch.max(C) / 2
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    ## initialization 
    sigma = np.sqrt(2 * np.log(N)) / np.sqrt(N) / L / lbda
    tau = tau0 = 1 / (sigma * L * L)
    theta = 1
    gamma = eps / (4 * np.log(N))
    TN = it = matop = time = 0
    print("Starting (regularized) Hybrid Primal Dual")
    while it <= niter:
        # check current solution
        if it % tic == tic - 1 or it == 0 or niter == it:
            val = torch.sum(Xe * C)
            if Fixed_marginal:
                feas_error = torch.sum(torch.abs(nu - torch.sum(Xe, axis=0)))
                denergy = torch.sum(ve * nu) + torch.sum(mu * (torch.min(C - ve[None, :], axis=1)[0]))
            else:
                feas_error = (torch.sum(torch.abs(mu - torch.sum(Xe, axis=1)))
                              + torch.sum(torch.abs(nu - torch.sum(Xe, axis=0))))
                denergy = torch.sum(ue * mu + ve * nu) + torch.min(C - ue[:, None] - ve[None, :])
            Xe_feas = Round(Xe, mu, nu)
            proj_val = torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            TIME.append(time)
            gap = val + lbda * feas_error - denergy
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter == it:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        ## main loop
        st = datetime.datetime.now()
        ## update X
        if delta > 0:
            X, nit = proxentropy(X ** (1 / (1 + gamma * sigma)),
                                 sigma * (C - u_[:, None] - v_[None, :]) / (1 + gamma * sigma), delta)
        else:
            X = torch.exp((torch.log(X) - sigma * (C - u[:, None] - v[None, :])) / (1 + gamma * sigma))
        if Fixed_marginal:
            X = (mu[:, None] * X) / torch.sum(X, axis=1, keepdim=True)
        X = X / torch.sum(X)
        matop += 1
        theta = 1 / np.sqrt(1 + gamma * sigma)
        TNold = TN
        TN += tau / tau0
        ## update u,v
        if not Fixed_marginal:
            u_old = u
            u = torch.clamp(u + tau * (mu - torch.sum(X, axis=1)), min=-lbda, max=lbda)
            u_ = u + theta * (u - u_old)
        v_old = v
        v = torch.clamp(v + tau * (nu - torch.sum(X, axis=0)), min=-lbda, max=lbda)
        v_ = v + theta * (v - v_old)
        ## ergodic average
        Xe = (TNold * Xe + tau / tau0 * X) / TN
        if not Fixed_marginal:
            ue = (TNold * ue + tau / tau0 * u) / TN
        ve = (TNold * ve + tau / tau0 * v) / TN
        it = it + 1
        sigma = sigma * theta
        tau = tau / theta
        end = datetime.datetime.now()
        time += (end - st).total_seconds() * 1000


def HPD_ls(C, mu, nu, niter, tic, eps, Fixed_marginal=True, delta=0, Tlim=20000, shrinktau=0.75, ls_criteria=''):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    N = len(C)
    u = torch.zeros(N)
    uold = u.clone()
    du = u.clone()
    u_ = u.clone()
    ue = u.clone()
    v = torch.zeros(N)
    if delta > 0:
        X = torch.zeros((N, N))
        Fixed_marginal = False
    else:
        # X = torch.ones((N,N))/N/N
        X = mu[:, None] * nu[None, :]
    Xe = X.clone()
    ve = v.clone()
    lbda = torch.max(C) / 2
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    sigma = np.sqrt(2 * np.log(N)) / np.sqrt(N) / L / lbda
    tau = 1 / (sigma * L * L)
    beta = sigma / tau  # beta of Malitsky Pock
    theta = 1
    stau = 0
    print("Starting (non-regularized) Hybrid Primal Dual with linesearch")
    if not Fixed_marginal:
        unext = torch.clamp(u + tau * (1 - delta) * (mu - torch.sum(X, axis=1)), min=-lbda, max=lbda)
    vnext = torch.clamp(v + tau * (1 - delta) * (nu - torch.sum(X, axis=0)), min=-lbda, max=lbda)
    it = time = matop = 0
    early_stop = False
    while it <= niter:
        # Check current solution
        if it % tic == tic - 1 or it == 0 or niter == it or early_stop:
            val = torch.sum(C * Xe)
            if Fixed_marginal:
                feas_error = torch.sum(torch.abs(nu - torch.sum(Xe, axis=0)))
                denergy = torch.sum(ve * nu) + torch.sum(mu * (torch.min(C - ve[None, :], axis=1)[0]))
            else:
                feas_error = (torch.sum(torch.abs(mu - torch.sum(Xe, axis=1)))
                              + torch.sum(torch.abs(nu - torch.sum(Xe, axis=0))))
                denergy = torch.sum(ue * mu + ve * nu) + torch.min(C - ue[:, None] - ve[None, :])
            Xe_feas = Round(Xe, mu, nu)
            proj_val = torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            gap = val + lbda * feas_error - denergy
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            TIME.append(time)
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter == it or early_stop:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        ## main loop
        st = datetime.datetime.now()
        if not Fixed_marginal:
            uold = u.clone()
            u = unext.clone()
        vold = v.clone()
        v = vnext.clone()
        ## linesearch
        tauold = tau.clone()
        tau = tau * np.sqrt(1 + theta)
        Xold = X.clone()
        it_inner = 0
        while 1:  ## inner loop
            theta = tau / tauold
            sigma = tau * beta
            if not Fixed_marginal:
                u_ = u + theta * (u - uold)
            v_ = v + theta * (v - vold)
            if delta > 0:
                X, nit = proxentropy(Xold, sigma * (C - u_[:, None] - v_[None, :]), delta)
            else:
                X = Xold * torch.exp(-sigma * (C - u_[:, None] - v_[None, :]))
            if Fixed_marginal:
                X = X * (mu[:, None] / torch.sum(X, axis=1, keepdim=True))
            X = X / torch.sum(X)
            matop += 1
            if not Fixed_marginal:
                unext = torch.clamp(u + tau * (mu - torch.sum(X, axis=1)), min=-lbda, max=lbda)
                du = u_ - unext
            vnext = torch.clamp(v + tau * (nu - torch.sum(X, axis=0)), min=-lbda, max=lbda)
            dv = v_ - vnext
            ## linesearch stopping
            if delta > 0:
                Xdelta = (1 - delta) * X + delta / N / N
                Xdelta_old = (1 - delta) * Xold + delta / N / N
                LHS = tau * np.sqrt(
                    torch.sum(torch.sum(X - Xold, axis=0) ** 2) + torch.sum(torch.sum(X - Xold, axis=1) ** 2))
                RHS = (torch.sum(du ** 2) / 2 / tau + torch.sum(dv ** 2) / 2 / tau +
                       0.95 * 1 / sigma / (1 - delta) * torch.sum(Xdelta * torch.log(Xdelta / Xdelta_old)))
            else:
                LHS, RHS = 1, 0
                if ls_criteria == 'JV':  # Jiang-Vandenberghe
                    er = 1e-10
                    LHS = tau * (torch.sum(du * torch.sum(X - Xold, axis=1)) + torch.sum(
                        dv * torch.sum(X - Xold, axis=0)))
                    RHS = torch.sum(du ** 2 + dv ** 2) / 2 + 1 / beta * torch.sum(X * torch.log((er + X) / (er + Xold)))
                if ls_criteria == 'MP':  # Malitsky-Pock
                    LHS = tau * np.sqrt(
                        torch.sum(torch.sum(X - Xold, axis=0) ** 2) + torch.sum(torch.sum(X - Xold, axis=1) ** 2))
                    RHS = 1 / np.sqrt(beta) * torch.sum(torch.abs(X - Xold))
            if tau <= 1 / np.sqrt(beta) / L or LHS <= RHS:
                break
            if it_inner > 2000 * shrinktau:
                print("Numerical issues")
                early_stop = True
                break
            tau = tau * shrinktau
            it_inner += 1
        # ergodic averages
        Xe = (tau * X + stau * Xe) / (tau + stau)
        if not Fixed_marginal:
            ue = (tau * u_ + stau * ue) / (tau + stau)
        ve = (tau * v_ + stau * ve) / (tau + stau)
        stau = stau + tau
        it += 1
        end = datetime.datetime.now()
        time += (end - st).total_seconds() * 1000


def regHPD_ls(C, mu, nu, niter, tic, eps, Fixed_marginal=True, delta=0, Tlim=20000, shrinktau=0.75, C_beta1=1000,
              ls_criteria=''):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    SUMTAU = []
    N = len(C)
    u = torch.zeros(N)
    uold = u.clone()
    unext = u.clone()
    du = u.clone()
    u_ = u.clone()
    ue = u.clone()
    v = torch.zeros(N)
    vold = v.clone()
    vnext = v.clone()
    dv = v.clone()
    v_ = v.clone()
    ve = v.clone()
    if delta > 0:
        X = torch.zeros((N, N)) + delta / N / N
        Fixed_marginal = False
    else:
        # X = torch.ones((N,N))/N/N
        X = mu[:, None] * nu[None, :]
    Xe = X.clone()
    Xold = X.clone()
    lbda = torch.max(C) / 2
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    ## initialization
    gamma = eps / (4 * np.log(N))
    beta1 = C_beta1 * 2 * np.log(N) / N / lbda / lbda
    sq_beta = (beta1 * gamma + np.sqrt(beta1 * beta1 * gamma * gamma + 4 * L * beta1 * L)) / 2 / L
    beta = sq_beta * sq_beta
    tau = 1 / sq_beta / L
    theta = gamma * np.sqrt(beta) / L
    sigma = tau * beta
    stau = it = matop = time = 0
    early_stop = False
    print("Starting (regularized) Hybrid PrimalDual with linesearch")
    while it <= niter:
        # check current solution
        if it % tic == tic - 1 or it == 0 or it == niter or early_stop:
            val = torch.sum(Xe * (C + gamma * torch.log(Xe)))
            if not Fixed_marginal:
                B = (-C + ue[:, None] + ve[None, :]) / gamma
                feas_error = (torch.sum(torch.abs(mu - torch.sum(Xe, axis=1)))
                              + torch.sum(torch.abs(nu - torch.sum(Xe, axis=0))))
                denergy = torch.sum(ue * mu + ve * nu) - gamma * torch.logsumexp(B, axis=(0, 1))
            else:
                B = (-C + ve[None, :]) / gamma
                feas_error = torch.sum(torch.abs(nu - torch.sum(Xe, axis=0)))
                denergy = torch.sum(ve * nu) + gamma * torch.sum(mu * (torch.log(mu) - torch.logsumexp(B, axis=1)))
            Xe_feas = Round(Xe, mu, nu)
            proj_val = torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            TIME.append(time)
            gap = val + lbda * feas_error - denergy
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            SUMTAU.append(stau)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or it == niter or early_stop:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        # Main loop
        st = datetime.datetime.now()
        if not Fixed_marginal:
            uold = u.clone()
            u = unext.clone()
        vold = v.clone()
        v = vnext.clone()
        beta = beta / (1 + gamma * beta * tau)
        tauold = tau
        tau = tau * np.sqrt(1 + theta)
        Xold = X.clone()
        # linesearch
        it_inner = 0
        while 1:
            theta = tau / tauold
            sigma = tau * beta
            if not Fixed_marginal:
                u_ = u + theta * (u - uold)
            v_ = v + theta * (v - vold)
            ## update X
            if delta > 0:
                coef = 1 / (1 + gamma * sigma)
                X, nit = proxentropy(Xold ** coef, sigma * (C - u_[:, None] - v_[None, :]) * coef, delta)
            else:
                aux = (torch.log(Xold) - sigma * (C - u_[:, None] - v_[None, :])) / (1 + gamma * sigma)
                X = torch.exp(aux - torch.max(aux))
            if Fixed_marginal:
                X = X * (mu[:, None] / torch.sum(X, axis=1, keepdim=True))
            X = X / torch.sum(X)
            matop += 1
            ## update u,v
            if not Fixed_marginal:
                unext = torch.clamp(u + tau * (mu - torch.sum(X, axis=1)), min=-lbda, max=lbda)
                du = u_ - unext
            vnext = torch.clamp(v + tau * (nu - torch.sum(X, axis=0)), min=-lbda, max=lbda)
            dv = v_ - vnext
            ## linesearch stopping
            if ls_criteria == 'JV':  # Jiang-Vandenberghe
                er = 1e-10
                LHS = tau * (torch.sum(du * torch.sum(X - Xold, axis=1)) + torch.sum(dv * torch.sum(X - Xold, axis=0)))
                RHS = torch.sum(du ** 2 + dv ** 2) / 2 + 1 / beta * torch.sum(X * torch.log((X + er) / (Xold + er)))
            if ls_criteria == 'MP':  # Malitsky-Pock criteria
                LHS = tau * np.sqrt(
                    torch.sum(torch.sum(X - Xold, axis=0) ** 2) + torch.sum(torch.sum(X - Xold, axis=1) ** 2))
                RHS = 1 / np.sqrt(beta) * torch.sum(torch.abs(X - Xold))
            if ls_criteria == '':
                LHS, RHS = 1, 0
            if tau <= 1 / np.sqrt(beta) / L or LHS <= RHS:
                break
            if it_inner > 200 * shrinktau:
                print("Numerical issues")
                early_stop = True
                break
            tau = tau * shrinktau
            it_inner += 1
        # ergodic averages
        Xe = (tau * X + stau * Xe) / (tau + stau)
        if not Fixed_marginal:
            ue = (tau * u_ + stau * ue) / (tau + stau)
        ve = (tau * v_ + stau * ve) / (tau + stau)
        stau = stau + tau
        end = datetime.datetime.now()
        time = time + (end - st).total_seconds() * 1000
        it += 1


##############################################################################
#############  Other methods in the literature ###############################
##############################################################################


def Sinkhorn(C, mu, nu, niter, tic, eps, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    N = len(C)
    f = torch.zeros(N)
    g = torch.zeros(N)
    gamma = eps / 4 / np.log(N)
    logB = (f[:, None] + g[None, :] - C) / gamma
    it = matop = 0
    print("Starting (torch) Sinkhorn (log-implementation)")
    time, err = 0, 1e-7
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            B = torch.exp(logB)
            B = B / torch.sum(B)
            val = torch.sum(B * C)
            feas_error = (torch.sum(torch.abs(mu - torch.sum(B, axis=1)))
                          + torch.sum(torch.abs(nu - torch.sum(B, axis=0))))
            ##Primal energy
            lse_logB = torch.logsumexp(logB, axis=(0, 1))
            lbda = torch.max(C)
            entropy = gamma * torch.sum(B * (logB - lse_logB))
            penergy = val + entropy + lbda * feas_error
            ##Dual energy
            Y = (f[:, None] + g[None, :] - C) / gamma
            lseY = torch.logsumexp(Y, axis=(0, 1))
            denergy = (torch.sum(f * mu + g * nu) - gamma * lseY)
            ## gap
            gap = penergy - denergy
            B_feas = Round(B, mu, nu)
            proj_val = torch.sum(C * B_feas)
            TIME.append(time)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter <= it:
                break
        st = datetime.datetime.now()
        if it % 2 == 1:
            f = f + (torch.log(mu + err) - torch.logsumexp(logB, axis=1)) * gamma
        else:
            g = g + (torch.log(nu + err) - torch.logsumexp(logB, axis=0)) * gamma
        logB = (f[:, None] + g[None, :] - C) / gamma
        it += 1
        matop += 1
        end = datetime.datetime.now()
        time = time + (end - st).total_seconds() * 1000
    return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP


## Accelerated Gradient Descent
def AGD(C, mu, nu, niter, tic, eps, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    st = datetime.datetime.now()
    N = len(C)
    gamma = eps / (4 * np.log(N))  # eps/(2*np.log(N))
    eps = eps / (8 * torch.max(C))
    muo = mu.clone()
    nuo = nu.clone()
    mu = (1 - eps / 8) * mu + eps / (8 * N)
    nu = (1 - eps / 8) * nu + eps / (8 * N)
    B = torch.ones(N, N) / N / N
    fx = torch.zeros(N)
    gx = fx.clone()
    logBx = (fx[:, None] + gx[None, :] - C) / gamma
    fy = fx.clone()
    gy = fx.clone()
    fz = fx.clone()
    gz = fx.clone()
    L = 1
    matop = alpha = beta = it = 0
    print("Starting AGD(torch) with backtracking")
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            feas_error = (torch.sum(torch.abs(mu - torch.sum(B, axis=1)))
                          + torch.sum(torch.abs(nu - torch.sum(B, axis=0))))
            val = torch.sum(B * C)
            B_feas = Round(B, muo, nuo)
            proj_val = torch.sum(C * B_feas)
            lbda = torch.max(C)
            entropy = gamma * torch.sum(B * torch.log(B))
            penergy = val + entropy + lbda * feas_error
            Y = (fx[:, None] + gx[None, :] - C) / gamma
            lseY = torch.logsumexp(Y, axis=(0, 1))
            denergy = torch.sum(fx * mu + gx * nu) - gamma * lseY
            gap = penergy - denergy
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter == it:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        cond_strong = 1
        fy_ = fy
        gy_ = gy
        fz_ = fz
        gz_ = gz
        beta_ = beta
        M = L / 2
        k = 0
        while cond_strong > 0:
            M = 2 * M
            alpha = (1 + np.sqrt(1 + 4 * M * beta_)) / (2 * M)
            beta = beta_ + alpha
            tau = np.min((alpha / beta, .99))
            fx = tau * fz_ + (1 - tau) * fy_
            gx = tau * gz_ + (1 - tau) * gy_
            logBx = (fx[:, None] + gx[None, :] - C) / gamma
            logBx_stable = logBx - torch.max(logBx)
            Bx_stable = torch.exp(logBx_stable)
            matop = matop + 1
            lse_logBx = torch.logsumexp(torch.reshape(logBx, (-1,)), axis=0)
            grad_f = torch.sum(Bx_stable, axis=1) / torch.sum(Bx_stable) - mu
            grad_g = torch.sum(Bx_stable, axis=0) / torch.sum(Bx_stable) - nu
            fz = fz_ - alpha * grad_f
            gz = gz_ - alpha * grad_g
            fy = tau * fz + (1 - tau) * fy_
            gy = tau * gz + (1 - tau) * gy_
            logBy = (fy[:, None] + gy[None, :] - C) / gamma
            lse_logBy = torch.logsumexp(torch.reshape(logBy, (-1,)), axis=0)
            phix = gamma * lse_logBx - torch.sum(fx * mu) - torch.sum(gx * nu)
            phiy = gamma * lse_logBy - torch.sum(fy * mu) - torch.sum(gy * nu)
            cond_strong = (phiy - phix - torch.sum(grad_f * (fy - fx)) - torch.sum(grad_g * (gy - gx))
                           - M / 2 * (torch.sum((fy - fx) ** 2) + torch.sum((gy - gx) ** 2)))
            k = k + 1
        it = it + 1
        B = tau * Bx_stable / torch.sum(Bx_stable) + (1 - tau) * B


## delta-reg AGD
def AGDdelta(C, mu, nu, niter, tic, eps, delta, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    st = datetime.datetime.now()
    N = len(C)
    gamma = eps / (2 * np.log(N))
    eps = eps / (8 * torch.max(C))
    muo = mu.clone()
    nuo = nu.clone()
    mu = (1 - delta) * mu + delta / N
    nu = (1 - delta) * nu + delta / N
    mu = (1 - eps / 8) * mu + eps / (8 * N)
    nu = (1 - eps / 8) * nu + eps / (8 * N)
    X = delta * torch.ones((N, N)) / N / N
    Xe = X.clone()
    fx = torch.zeros(N)
    gx = fx.clone()
    fy = fx.clone()
    gy = fx.clone()
    fz = fx.clone()
    gz = fx.clone()
    L = 1
    matop = alpha = beta = it = 0
    print("Starting AGD sparse")
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or niter == it:
            Xee = torch.clamp((Xe - delta / N / N) / (1 - delta), min=0)
            feas_error = (torch.sum(torch.abs(mu - torch.sum(Xee, axis=1)))
                          + torch.sum(torch.abs(nu - torch.sum(Xee, axis=0))))
            val = torch.sum(Xee * C)
            Xee_feas = Round(Xee, muo, nuo)
            proj_val = torch.sum(C * Xee_feas)
            lbda = torch.max(C)
            # lse_logB = torch.logsumexp(logBx,axis=(0,1))
            entropy = gamma * torch.sum(Xee * torch.log(Xee))
            penergy = val + entropy + lbda * feas_error
            Y = fx[:, None] + gx[None, :] - C / gamma
            lseY = torch.logsumexp(Y, axis=(0, 1))
            denergy = gamma * (torch.sum(fx * mu + gx * nu) - lseY)
            gap = penergy - denergy
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            GAP.append(gap.item())
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter <= it:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        cond_strong = 1
        fy_ = fy.clone()
        gy_ = gy.clone()
        fz_ = fz.clone()
        gz_ = gz.clone()
        beta_ = beta + 0
        M = L / 2
        it_inner = 0
        while cond_strong > 0:
            M = 2 * M
            alpha = (1 + np.sqrt(1 + 4 * M * beta_)) / (2 * M)
            beta = beta_ + alpha
            tau = np.min((alpha / beta, .99))
            fx = tau * fz_ + (1 - tau) * fy_
            gx = tau * gz_ + (1 - tau) * gy_
            ### prox entropy
            aux = (-C + fx[:, None] + gx[None, :]) / gamma
            Z = torch.exp(aux)
            s, nit, sold = 0, 0, 1
            while abs(s - sold) > 1e-6:
                boo = Z > s * delta / N / N
                sold = s + 0
                s = torch.sum(Z[boo]) / (1 - delta + delta / N / N * boo.sum())
            X = torch.clamp(Z / s, min=delta / N / N)
            logX = torch.log(X)
            matop += 1
            grad_fx = torch.sum(X, axis=1) - mu
            grad_gx = torch.sum(X, axis=0) - nu
            fz = fz_ - alpha * grad_fx
            gz = gz_ - alpha * grad_gx
            fy = tau * fz + (1 - tau) * fy_
            gy = tau * gz + (1 - tau) * gy_
            ### prox entropy
            aux = (-C + fy[:, None] + gy[None, :]) / gamma
            Z = torch.exp(aux)
            sold, s = 1, 0
            while abs(s - sold) > 1e-6:
                boo = Z > s * delta / N / N
                sold = s + 0
                s = torch.sum(Z[boo]) / (1 - delta + delta / N / N * boo.sum())
            Y = torch.clamp(Z / s, min=delta / N / N)
            logY = torch.log(Y)
            phix = -(torch.sum(X * (C + gamma * logX - fx[:, None] - gx[None, :])) + torch.sum(fx * mu + gx * nu))
            phiy = -(torch.sum(Y * (C + gamma * logY - fy[:, None] - gy[None, :])) + torch.sum(fy * mu + gy * nu))
            cond_strong = (phiy - phix - torch.sum(grad_fx * (fy - fx)) - torch.sum(grad_gx * (gy - gx))
                           - M / 2 * (torch.sum((fy - fx) ** 2) + torch.sum((gy - gx) ** 2)))
            it_inner += 1
        it += 1
        Xe = tau * X + (1 - tau) * Xe


# Mirror prox
def MirrorProx(C, mu, nu, niter, tic, eps, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    TIME = []
    MATOP = []
    GAP = []
    N = len(C)
    st = datetime.datetime.now()
    X = torch.zeros(N, N) / N / N
    f = torch.zeros(N)
    g = torch.zeros(N)
    vf = torch.zeros(N)
    vg = torch.zeros(N)
    U = torch.zeros(N, N)
    X_out = torch.ones(N, N) / N / N
    f_out = torch.zeros(N)
    g_out = torch.zeros(N)
    maxC = torch.max(C)
    eta = 1 / (4 * maxC * np.sqrt(6 * N * np.log(N)))
    alpha = 2 * eta * maxC * N
    gamma = 3 * eta * np.log(N)
    lbda = 2 * maxC
    L = np.sqrt(2)
    gamma = np.sqrt(2 * np.log(N)) / np.sqrt(N) / L / lbda
    alpha = 1 / (gamma * L * L)
    print("Starting Mirror prox")
    matop, it = 0, 0
    while it <= niter:
        vf = torch.clamp(f + alpha * (mu - torch.sum(X, axis=1)), min=-lbda, max=lbda)
        vg = torch.clamp(g + alpha * (nu - torch.sum(X, axis=0)), min=-lbda, max=lbda)
        aux = X * torch.exp(gamma * (-C + f[:, None] + g[None, :]))
        U = aux / torch.sum(aux)
        f = torch.clamp(f + alpha * (mu - torch.sum(U, axis=1)), min=-lbda, max=lbda)
        g = torch.clamp(g + alpha * (nu - torch.sum(U, axis=0)), min=-lbda, max=lbda)
        aux = X * torch.exp(gamma * (-C + vf[:, None] + vg[None, :]))
        matop += 2
        X = aux / torch.sum(aux)
        X_out = it / (it + 1) * X_out + U / (it + 1)
        f_out = it / (it + 1) * f_out + vf / (it + 1)
        g_out = it / (it + 1) * g_out + vg / (it + 1)
        it += 1
        if it % tic == tic - 1 or it == 1 or niter == it:
            val = torch.sum(C * X_out)
            feas_error = (torch.sum(torch.abs(torch.sum(X_out, axis=1) - mu))
                          + torch.sum(torch.abs(torch.sum(X_out, axis=0) - nu)))
            X_feas = Round(X_out, mu, nu)
            VALUES.append(val.item())
            proj_val = torch.sum(C * X_feas)
            FEAS.append(feas_error.item())
            denergy = torch.sum(f_out * mu + g_out * nu) + torch.min(C - f_out[:, None] - g_out[None, :])
            gap = val + lbda * feas_error - denergy
            GAP.append(gap.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or it >= niter:
                break
    return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP


##########################################################################

# Frank-wolfe
def FrankWolfe(C, mu, nu, niter, tic, eps, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    MATOP = []
    N = len(C)
    # X = torch.ones((N,N))/N/N
    X = mu[:, None] * nu[None, :]
    eta = 500
    it, time, matop = 0, 0, 0
    print("Starting Frank Wolfe")
    while it <= niter:
        # check current solution
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = torch.sum(X * C)
            feas_error = torch.sum(torch.abs(nu - torch.sum(X, axis=0)))
            X_feas = Round(X, mu, nu)
            proj_val = torch.sum(C * X_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            TIME.append(time)
            gap = 0  # val+lbda*feas_error-denergy
            GAP.append(gap)
            PROJVAL.append(proj_val.item())
            MATOP.append(matop)
            Fval = val + eta / 2 * torch.sum((nu - torch.sum(X, axis=0)) ** 2)
            print('iter', it, 'F', Fval.item(), 'value', val.item(), 'errorL1', feas_error.item(), 'pval',
                  proj_val.item())
            if time / 1000 > Tlim or it == niter:
                return VALUES, FEAS, TIME, GAP, PROJVAL, MATOP
        st = datetime.datetime.now()
        Xold = X.clone()
        aux1 = nu - torch.sum(Xold, axis=0)
        aux = torch.argmin(C - eta * aux1[None, :], dim=1)
        X = torch.zeros((N, N))
        for i in range(N):
            X[i, aux[i]] = mu[i]
        matop = matop + 1
        aux2 = torch.sum(X - Xold, axis=0)
        alpha = -(torch.sum(C * (X - Xold)) - eta * torch.sum(aux1 * aux2)) / (eta * torch.sum(aux2 * aux2))
        # print('alpha',alpha.item(),'desc', torch.sum((C-eta*aux1[None,:])*(X-Xold)))
        alpha = torch.clamp(alpha, min=0, max=1)
        X = Xold + alpha * (X - Xold)
        end = datetime.datetime.now()
        time = time + (end - st).total_seconds() * 1000
        it += 1
