"""
Updated on Jun 2021
@author: Juan Pablo Contreras

Methods for Optimal Transport
HPD: non-regularized Hybrid Primal Dual
regHPD: regularized Hybrid Primal Dual
HPD_ls: non-regularized Hybrid Primal Dual with linesearch
regHPD_ls: regularized Hybrid Primal Dual with linesearch


From the literature:
AGD: Accelerated Gradient Descent with backtracking
MD: Mirror descent

"""

import numpy as np
import torch
import datetime
import ot

torch.set_default_tensor_type(torch.DoubleTensor)


#########################################################################
############# Auxiliar functions  ###############################
#########################################################################


def write(name, val, error, time, proj_val, nu):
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
        file.write(str(proj_val[i]) + "\n")
    for i in range(len(nu)):
        file.write(str(nu[i]) + "\n")


def proxentropy(x, p, delta=0):  # needs delta < 1/2 (typically small)
    nit = 0
    sh = x.shape
    x = torch.reshape(x, [-1])
    p = torch.reshape(p, [-1])
    n = torch.numel(x)
    dn = delta / n
    y = x * torch.exp(-p)
    # y = ((1-delta)*x+dn)*torch.exp(-p)
    s = 0
    er = 1
    while er > 1e-6:
        boo = y > s * dn
        er = s + 0
        s = torch.sum(y[boo]) / (1 - delta + dn * boo.sum())
        er = torch.max(torch.abs(s - er))  # al-er>0 normalement
        nit = nit + 1
    y = torch.clamp(y / s, min=dn)  # here normally y.sum=1
    return torch.reshape(y, sh), nit
    # return torch.reshape((y-dn)/(1-delta),sh),nit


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


#########################################################################
############# True Optimum ###############################################
#########################################################################
def True_optimum(C, mu):
    C = C.cpu().detach().numpy()
    mu = mu.cpu().detach().numpy()
    st = datetime.datetime.now()
    nu = ot.lp.barycenter(np.transpose(mu), C)
    # nu = ot.barycenter(np.transpose(mu), C, 0.0001)
    end = datetime.datetime.now()
    time = (end - st).total_seconds() * 1000
    return nu, time


#########################################################################
############# Primal Dual ###############################################
#########################################################################

def HPD(C, mu, niter, tic, eps, w, Fixed_marginal=True, delta=0, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    m = len(mu)
    N = len(mu[0])
    u = torch.zeros(m, N)
    v = u.clone()
    u_ = u.clone()
    v_ = v.clone()
    if delta > 0:
        X = torch.zeros((m, N, N))
        Fixed_marginal = False
    else:
        X = torch.ones((m, N, N)) / N / N
    print(torch.sum(X))
    Xe = X.clone()
    ue = u.clone()
    ve = v.clone()
    lbda = torch.max(C) / 2
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    sigma = np.sqrt(2 * np.log(N)) / np.sqrt(m * N) / L / lbda
    tau = 1 / (sigma * L * L)
    theta = 1
    it = 0
    st = datetime.datetime.now()
    print("Starting (non-regularized) Hybrif Primal Dual")
    lhat = m - 1
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = feas_error = proj_val = 0
            nue = torch.sum(Xe[lhat], axis=0)
            for l in range(m):
                val += w[l] * torch.sum(C * Xe[l])
                if Fixed_marginal:
                    feas_error += w[l] * torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0)))
                else:
                    feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(Xe[l], axis=1)))
                                          + torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0))))
                Xe_feas = Round(Xe[l], mu[l], nue)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or it == niter:
                return VALUES, FEAS, TIME, PROJVAL, nue.data.cpu().numpy()
        # update X
        if delta > 0:
            for l in range(m):
                X[l], nit = proxentropy(X[l], sigma * (C - u_[l][:, None] - v_[l][None, :]), delta)
        else:
            for l in range(m):
                X[l] = X[l] * torch.exp(-sigma * (C - u_[l][:, None] - v_[l][None, :]))
            if Fixed_marginal:
                for l in range(m):
                    X[l] = (mu[l][:, None] * X[l]) / torch.sum(X[l], axis=1, keepdim=True)
        for l in range(m):
            X[l] = X[l] / torch.sum(X[l])
            # update u,v
        if not Fixed_marginal:
            u_old = u
            for l in range(m):
                u[l] = torch.clamp(u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)), min=-lbda, max=lbda)
            u_ = u + theta * (u - u_old)
        v_old = v
        for l in range(m):
            v[l] = torch.clamp(v[l] + tau * (torch.sum(X[lhat] - X[l], axis=0)), min=-lbda, max=lbda)
        v_ = v + theta * (v - v_old)
        v_[lhat] = 0 * v_[lhat]
        v_[lhat] = -torch.sum(w[:, None] * v_, axis=0) / w[lhat]
        Xe = (it * Xe + X) / (it + 1)
        ue = (it * ue + u) / (it + 1)
        ve = (it * ve + v) / (it + 1)
        ve[lhat] = 0 * ve[lhat]
        ve[lhat] = -torch.sum(w[:, None] * ve, axis=0) / w[lhat]
        it += 1


def regHPD(C, mu, niter, tic, eps, w, delta=0, Fixed_marginal=True, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    N = len(mu[0])
    m = len(mu)
    u = torch.zeros(m, N)
    v = u.clone()
    if delta > 0:
        X = torch.zeros((m, N, N))
        Fixed_marginal = False
    else:
        X = torch.ones((m, N, N)) / N / N
    u_ = u.clone()
    v_ = v.clone()
    Xe = X.clone()
    ue = u.clone()
    ve = v.clone()
    lbda = torch.max(C) / 2
    gamma = eps / 4 / np.log(N)
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    tau = np.sqrt(2 * np.log(N)) / np.sqrt(N * m) / L / lbda
    sigma = 1 / (tau * L * L)
    sigma0 = sigma
    Si = 0.0
    it = 0
    st = datetime.datetime.now()
    print("Starting Accelerated Primal-Dual")
    lhat = m - 1
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = feas_error = proj_val = 0
            nue = torch.sum(Xe[lhat], axis=0)
            for l in range(m):
                val += w[l] * torch.sum(C * Xe[l])
                if Fixed_marginal:
                    feas_error += w[l] * torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0)))
                else:
                    feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(Xe[l], axis=1)))
                                          + torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0))))
                Xe_feas = Round(Xe[l], mu[l], nue)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or it == niter:
                return VALUES, FEAS, TIME, PROJVAL, nue.data.cpu().numpy()
        # update X
        if delta > 0:
            X[l], nit = proxentropy(X[l] ** (1 / (1 + gamma * sigma)),
                                    sigma * (C - u_[l][:, None] - v_[l][None, :]) / (1 + gamma * sigma), delta)
        else:
            for l in range(m):
                X[l] = torch.exp((torch.log(X[l]) - tau * (C - u_[l][:, None] - v_[l][None, :])) / (1 + gamma * tau))
                if Fixed_marginal:
                    X[l] = (mu[l][:, None] * X[l]) / torch.sum(X[l], axis=1, keepdim=True)
                else:
                    X[l] = X[l] / torch.sum(X[l])
        # update u,v    
        if not Fixed_marginal:
            for l in range(m):
                u_[l] = torch.clamp(u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)), min=-lbda, max=lbda)
        for l in range(m):
            v_[l] = torch.clamp(v[l] + tau * torch.sum(X[lhat] - X[l], axis=0), min=-lbda, max=lbda)
        v_[lhat] = 0 * v_[lhat]
        v_[lhat] = -torch.sum(w[:, None] * v_, axis=0) / w[m - 1]
        theta = 1 / np.sqrt(1 + gamma * tau)
        u = u_ + theta * (u_ - u)
        if Fixed_marginal:
            temp = u
            u = u_
            u_ = temp
        v = v_ + theta * (v_ - v)
        # swap
        temp = v
        v = v_
        v_ = temp
        Siold = Si + 0.0
        s = sigma / sigma0
        Si += s
        Xe = (Siold * Xe + s * X) / Si
        ue = (Siold * ue + s * u) / Si
        ve = (Siold * ve + s * v) / Si
        ve[lhat] = 0 * ve[lhat]
        ve[lhat] = -torch.sum(w[:, None] * ve, axis=0) / w[m - 1]
        tau = tau * theta
        sigma = sigma / theta
        it += 1


def HPD_ls(C, mu, niter, tic, eps, w, Fixed_marginal=True, delta=0, Tlim=20000, ls_criteria=''):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    N = len(mu[0])
    m = len(mu)
    if delta > 0:
        X = torch.zeros((m, N, N))
        Fixed_marginal = False
    else:
        X = torch.ones((m, N, N)) / N / N
    Xe = X.clone()
    Xold = X.clone()
    u = torch.zeros(m, N)
    uold = u.clone()
    du = u.clone()
    unext = u.clone()
    ue = u.clone()
    u_ = u.clone()
    v = torch.zeros(m, N)
    vold = v.clone()
    dv = v.clone()
    vnext = v.clone()
    ve = v.clone()
    v_ = v.clone()
    lbda = torch.max(C) / 2
    if Fixed_marginal:
        L = 1
    else:
        L = np.sqrt(2)
    sigma = np.sqrt(2 * np.log(N)) / np.sqrt(N) / L / lbda
    tau = 1 / (sigma * L * L)
    beta = sigma / tau
    theta = 1
    shrinktau = .75
    stau = 0
    st = datetime.datetime.now()
    print("Starting Primal-Dual with linesearch")
    lhat = m - 1
    if not Fixed_marginal:
        for l in range(m):
            unext[l] = torch.clamp(u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)), min=-lbda, max=lbda)
    for l in range(m):
        vnext[l] = torch.clamp(v[l] + tau * torch.sum(X[lhat] - X[l], axis=0), min=-lbda, max=lbda)
    vnext[lhat] = 0 * vnext[lhat]
    vnext[lhat] = -torch.sum(w[:, None] * vnext, axis=0) / w[lhat]
    it = 0
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = feas_error = proj_val = 0
            nue = torch.sum(Xe[lhat], axis=0)
            for l in range(m):
                val += w[l] * torch.sum(C * Xe[l])
                if Fixed_marginal:
                    feas_error += w[l] * torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0)))
                else:
                    feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(Xe[l], axis=1)))
                                          + torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0))))
                Xe_feas = Round(Xe[l], mu[l], nue)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter == it:
                return VALUES, FEAS, TIME, PROJVAL, nue.data.cpu().numpy()
        # update g
        if not Fixed_marginal:
            uold = u.clone()
            u = unext.clone()
        vold = v.clone()
        v = vnext.clone()
        # update X with linesearch
        tauold = tau.clone()
        tau = tau * np.sqrt(1 + theta)
        Xold = X.clone()
        it_inner = 0
        while 1:
            theta = tau / tauold
            sigma = tau * beta
            if not Fixed_marginal:
                u_ = u + theta * (u - uold)
            v_ = v + theta * (v - vold)
            v_[lhat] = 0 * v_[lhat]
            v_[lhat] = -torch.sum(w[:, None] * v_, axis=0) / w[lhat]
            # update X
            if delta > 0:
                for l in range(m):
                    X[l], nit = proxentropy(Xold[l], sigma * (C - u_[l][:, None] - v_[l][None, :]), delta)
            else:
                for l in range(m):
                    X[l] = Xold[l] * torch.exp(-sigma * (C - u_[l][:, None] - v_[l][None, :]))
                    if Fixed_marginal:
                        X[l] = mu[l][:, None] * X[l] / torch.sum(X[l], axis=1, keepdim=True)
            for l in range(m):
                X[l] = X[l] / torch.sum(X[l])
            # update u,v
            if not Fixed_marginal:
                for l in range(m):
                    unext[l] = torch.clamp(u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)), min=-lbda, max=lbda)
                du = u_ - unext
            for l in range(m):
                vnext[l] = torch.clamp(v[l] + tau * torch.sum(X[lhat] - X[l], axis=0), min=-lbda, max=lbda)
            vnext[lhat] = 0 * vnext[lhat]
            vnext[lhat] = -torch.sum(w[:, None] * vnext, axis=0) / w[lhat]
            dv = v_ - vnext
            dv[lhat] = 0 * dv[lhat]
            dv[lhat] = -torch.sum(w[:, None] * dv, axis=0) / w[lhat]
            LHS, RHS = 0, 0
            if ls_criteria == 'JV':
                for l in range(m):
                    er = 1e-10
                    LHS += (torch.sum(du[l] * torch.sum(X[l] - Xold[l], axis=1)) + torch.sum(
                        dv[l] * torch.sum(X[l] - Xold[l], axis=0)))
                    RHS += (torch.sum(du[l] ** 2) / 2 / tau + torch.sum(dv[l] ** 2) / 2 / tau + 1 / sigma * torch.sum(
                        X[l] * torch.log((er + X[l]) / (er + Xold[l]))))
            if ls_criteria == 'MP':
                for l in range(l):
                    LHS += w[l] * tau * torch.sqrt(torch.sum(torch.sum(X[l] - Xold[l], axis=0)) ** 2 + torch.sum(
                        torch.sum(X[l] - Xold[l], axis=1)) ** 2)
                    RHS += w[l] * 1 / np.sqrt(beta) * torch.sum(abs(X[l] - Xold[l]))
            if ls_criteria == '':
                LHS, RHS = 1, 0
            if tau <= 1 / (L * np.sqrt(beta)) or LHS <= RHS:
                break
            if it_inner > 100:
                print("Numerical issues")
                break
            tau = tau * shrinktau
            it_inner += 1
        # ergodic averages
        Xe = (tau * X + stau * Xe) / (tau + stau)
        ue = (tau * u_ + stau * ue) / (tau + stau)
        ve = (tau * v_ + stau * ve) / (tau + stau)
        stau = stau + tau
        ve[lhat] = 0 * ve[lhat]
        ve[lhat] = -torch.sum(w[:, None] * ve, axis=0) / w[lhat]
        it += 1


def regHPD_ls(C, mu, w, niter, tic, eps, Fixed_marginal=True, delta=0, Tlim=20000, shrinktau=0.75, C_beta1=1,
              ls_criteria=''):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    N = len(C)
    m = len(mu)
    u = torch.zeros((m, N))
    uold = u.clone()
    unext = u.clone()
    du = u.clone()
    u_ = u.clone()
    ue = u.clone()
    v = torch.zeros((m, N))
    vold = v.clone()
    vnext = v.clone()
    dv = v.clone()
    v_ = v.clone()
    ve = v.clone()
    if delta > 0:
        X = torch.zeros((m, N, N))
        Fixed_marginal = False
    else:
        X = torch.ones((m, N, N)) / N / N
    Xe = X.clone()
    Xold = X.clone()
    lbda = torch.max(C) / 2
    L = np.sqrt(2)
    if Fixed_marginal:
        L = 1
    gamma = eps / (4 * np.log(N))
    beta1 = C_beta1 * 2 * np.log(N) / N / lbda / lbda
    sq_beta = (beta1 * gamma + np.sqrt(beta1 * beta1 * gamma * gamma + 4 * L * beta1 * L)) / 2 / L
    beta = sq_beta * sq_beta
    tau = 1 / sq_beta / L
    theta = gamma * np.sqrt(beta) / L
    sigma = tau * beta
    stau = 0
    st = datetime.datetime.now()
    print("Starting Accelerated Primal-Dual with linesearch")
    lhat = m - 1
    if not Fixed_marginal:
        for l in range(m):
            unext[l] = torch.clamp(u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)), min=-lbda, max=lbda)
    for l in range(m):
        vnext[l] = torch.clamp(v[l] + tau * torch.sum(X[lhat] - X[l], axis=0), min=-lbda, max=lbda)
    vnext[lhat] = 0 * vnext[lhat]
    vnext[lhat] = -torch.sum(w[:, None] * vnext, axis=0) / w[lhat]
    it = time = 0
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = feas_error = proj_val = 0
            Xee = 1 / (1 - delta) * (Xe - delta / N / N)
            nue = torch.sum(Xee[lhat], axis=0)
            for l in range(m):
                val += w[l] * torch.sum(C * Xee[l])
                if Fixed_marginal:
                    feas_error += w[l] * torch.sum(torch.abs(nue - torch.sum(Xee[l], axis=0)))
                else:
                    feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(Xee[l], axis=1)))
                                          + torch.sum(torch.abs(nue - torch.sum(Xee[l], axis=0))))
                Xe_feas = Round(Xee[l], mu[l], nue)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter == it:
                return VALUES, FEAS, TIME, PROJVAL, nue.data.cpu().numpy()
        if not Fixed_marginal:
            uold = u.clone()
            u = unext.clone()
        vold = v.clone()
        v = vnext.clone()
        # update X with linesearch
        tauold = tau
        tau = tau * np.sqrt(1 + theta)
        Xold = X.clone()
        beta = beta / (1 + gamma * beta * tau)
        it_inner = 0
        while 1:
            theta = tau / tauold
            sigma = beta * tau
            if not Fixed_marginal:
                u_ = u + theta * (u - uold)
            v_ = v + theta * (v - vold)
            v_[lhat] = 0 * v_[lhat]
            v_[lhat] = -torch.sum(w[:, None] * v_, axis=0) / w[lhat]
            if delta > 0:
                for l in range(m):
                    X[l], nit = proxentropy(Xold[l] ** (1 / (1 + gamma * sigma)),
                                            sigma * (C - u_[l][:, None] - v_[l][None, :]) / (1 + gamma * sigma), delta)
            else:
                for l in range(m):
                    X[l] = torch.exp(
                        (torch.log(Xold[l]) - sigma * (C - u_[l][:, None] - v_[l][None, :])) / (1 + gamma * sigma))
            if Fixed_marginal:
                for l in range(m):
                    X[l] = X[l] * (mu[l][:, None] / torch.sum(X[l], axis=1, keepdim=True))
            else:
                for l in range(m):
                    X[l] = X[l] / torch.sum(X[l])
            if not Fixed_marginal:
                for l in range(m):
                    unext[l] = torch.clamp(u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)), min=-lbda, max=lbda)
                du = u_ - unext
            for l in range(m):
                vnext[l] = torch.clamp(v[l] + tau * torch.sum(X[lhat] - X[l], axis=0), min=-lbda, max=lbda)
            vnext[lhat] = 0 * vnext[lhat]
            vnext[lhat] = -torch.sum(w[:, None] * vnext, axis=0) / w[lhat]
            dv = v_ - vnext
            dv[lhat] = 0 * dv[lhat]
            LHS, RHS = 0, 0
            if ls_criteria == 'JV':
                for l in range(m):
                    er = 1e-10
                    LHS += (torch.sum(du[l] * torch.sum(X[l] - Xold[l], axis=1)) + torch.sum(
                        dv[l] * torch.sum(X[l] - Xold[l], axis=0)))
                    RHS += (torch.sum(du[l] ** 2) / 2 / tau + torch.sum(dv[l] ** 2) / 2 / tau + 1 / sigma * torch.sum(
                        X[l] * torch.log((er + X[l]) / (er + Xold[l]))))
            if ls_criteria == 'MP':
                for l in range(l):
                    LHS += w[l] * tau * torch.sqrt(torch.sum(torch.sum(X[l] - Xold[l], axis=0)) ** 2 + torch.sum(
                        torch.sum(X[l] - Xold[l], axis=1)) ** 2)
                    RHS += w[l] * 1 / np.sqrt(beta) * torch.sum(abs(X[l] - Xold[l]))
            if ls_criteria == '':
                LHS, RHS = 1, 0
            if tau <= 1 / (L * np.sqrt(beta)) or LHS <= RHS:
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
        it = it + 1


def regHPD_ls_unbalanced(C, mu, w, niter, tic, eps, Fixed_marginal=True, delta=0, Tlim=20000, shrinktau=0.75, C_beta1=1,
                         ls_criteria='', eta=1):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    N = len(C)
    m = len(mu)
    u = torch.zeros((m, N))
    uold = u.clone()
    unext = u.clone()
    du = u.clone()
    u_ = u.clone()
    ue = u.clone()
    v = torch.zeros((m, N))
    vold = v.clone()
    vnext = v.clone()
    dv = v.clone()
    v_ = v.clone()
    ve = v.clone()
    if delta > 0:
        X = torch.zeros((m, N, N))
        Fixed_marginal = False
    else:
        X = torch.ones((m, N, N)) / N / N
    Xe = X.clone()
    Xold = X.clone()
    lbda = torch.max(C) / 2
    L = np.sqrt(2)
    if Fixed_marginal:
        L = 1
    gamma = eps / (4 * np.log(N))
    beta1 = C_beta1 * 2 * np.log(N) / N / lbda / lbda
    sq_beta = (beta1 * gamma + np.sqrt(beta1 * beta1 * gamma * gamma + 4 * L * beta1 * L)) / 2 / L
    beta = sq_beta * sq_beta
    tau = 1 / sq_beta / L
    theta = gamma * np.sqrt(beta) / L
    sigma = tau * beta
    stau = 0
    st = datetime.datetime.now()
    print("Starting (regularized) Hybrid Primal-Dual with linesearch (unbalanced)")
    lhat = m - 1
    if not Fixed_marginal:
        for l in range(m):
            unext[l] = eta / (tau + eta) * (u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)))
    for l in range(m):
        vnext[l] = eta / (tau + eta) * (v[l] + tau * torch.sum(X[lhat] - X[l], axis=0))
    vnext[lhat] = 0 * vnext[lhat]
    vnext[lhat] = -torch.sum(w[:, None] * vnext, axis=0) / w[lhat]
    it = time = 0
    while it <= niter:
        if it % tic == tic - 1 or it == 0 or it == niter:
            val = feas_error = proj_val = 0
            Xee = 1 / (1 - delta) * (Xe - delta / N / N)
            nue = torch.sum(Xee[lhat], axis=0)
            for l in range(m):
                val += w[l] * torch.sum(C * Xee[l])
                if Fixed_marginal:
                    feas_error += w[l] * torch.sum(torch.abs(nue - torch.sum(Xee[l], axis=0)))
                else:
                    feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(Xee[l], axis=1)))
                                          + torch.sum(torch.abs(nue - torch.sum(Xee[l], axis=0))))
                Xe_feas = Round(Xee[l], mu[l], nue)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim or niter == it:
                return VALUES, FEAS, TIME, PROJVAL, nue.data.cpu().numpy()
        if not Fixed_marginal:
            uold = u.clone()
            u = unext.clone()
        vold = v.clone()
        v = vnext.clone()
        # update X with linesearch
        tauold = tau
        tau = tau * np.sqrt(1 + theta)
        Xold = X.clone()
        beta = beta / (1 + gamma * beta * tau)
        it_inner = 0
        while 1:
            theta = tau / tauold
            sigma = beta * tau
            if not Fixed_marginal:
                u_ = u + theta * (u - uold)
            v_ = v + theta * (v - vold)
            v_[lhat] = 0 * v_[lhat]
            v_[lhat] = -torch.sum(w[:, None] * v_, axis=0) / w[lhat]
            if delta > 0:
                for l in range(m):
                    X[l], nit = proxentropy(Xold[l] ** (1 / (1 + gamma * sigma)),
                                            sigma * (C - u_[l][:, None] - v_[l][None, :]) / (1 + gamma * sigma), delta)
            else:
                for l in range(m):
                    X[l] = torch.exp(
                        (torch.log(Xold[l]) - sigma * (C - u_[l][:, None] - v_[l][None, :])) / (1 + gamma * sigma))
            if Fixed_marginal:
                for l in range(m):
                    X[l] = X[l] * (mu[l][:, None] / torch.sum(X[l], axis=1, keepdim=True))
            else:
                for l in range(m):
                    X[l] = X[l] / torch.sum(X[l])
            if not Fixed_marginal:
                for l in range(m):
                    unext[l] = eta / (tau + eta) * (u[l] + tau * (mu[l] - torch.sum(X[l], axis=1)))
                du = u_ - unext
            for l in range(m):
                vnext[l] = eta / (tau + eta) * (v[l] + tau * torch.sum(X[lhat] - X[l], axis=0))
            vnext[lhat] = 0 * vnext[lhat]
            vnext[lhat] = -torch.sum(w[:, None] * vnext, axis=0) / w[lhat]
            dv = v_ - vnext
            dv[lhat] = 0 * dv[lhat]
            LHS, RHS = 0, 0
            if ls_criteria == 'JV':
                for l in range(m):
                    er = 1e-10
                    LHS += (torch.sum(du[l] * torch.sum(X[l] - Xold[l], axis=1)) + torch.sum(
                        dv[l] * torch.sum(X[l] - Xold[l], axis=0)))
                    RHS += (torch.sum(du[l] ** 2) / 2 / tau + torch.sum(dv[l] ** 2) / 2 / tau + 1 / sigma * torch.sum(
                        X[l] * torch.log((er + X[l]) / (er + Xold[l]))))
            if ls_criteria == 'MP':
                for l in range(l):
                    LHS += w[l] * tau * torch.sqrt(torch.sum(torch.sum(X[l] - Xold[l], axis=0)) ** 2 + torch.sum(
                        torch.sum(X[l] - Xold[l], axis=1)) ** 2)
                    RHS += w[l] * 1 / np.sqrt(beta) * torch.sum(abs(X[l] - Xold[l]))
            if ls_criteria == '':
                LHS, RHS = 1, 0
            if tau <= 1 / (L * np.sqrt(beta)) or LHS <= RHS:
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
        it = it + 1


#############################################################################
#################### Other methods in the literature ########################
#############################################################################


# Accelerated Gradient Descent
def AGD(C, mu, niter, tic, eps, w, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    st = datetime.datetime.now()
    m = len(mu)
    N = len(mu[0])
    gamma = eps / (2 * np.log(N))  # eps/(2*np.log(N))
    muo = mu.clone()
    mu = (1 - eps / 8) * mu + eps / (8 * N)
    B = torch.ones(m, N, N) / N / N
    BB = B
    fx = torch.zeros((m, N))
    gx = torch.zeros((m, N))
    lse_logBx = torch.zeros(m)
    logBx = B.clone()
    fy = fx.clone()
    fz = fx.clone()
    gy = gx.clone()
    gz = gx.clone()
    grad_f = fx.clone()
    grad_g = gx.clone()
    alpha = 0
    beta = 0
    L = 1
    it = 0
    lhat = m - 1
    print("Starting AGD(torch) with backtracking")
    while it <= niter:
        cond_strong = 1
        fy_ = fy.clone()
        gy_ = gy.clone()
        fz_ = fz.clone()
        gz_ = gz.clone()
        beta_ = beta + 0
        M = L / 2
        k = 0
        cond_strong_s = 0
        while cond_strong > 0:
            M = 2 * M
            alpha = (1 + np.sqrt(1 + 4 * M * beta_)) / (2 * M)
            beta = beta_ + alpha
            tau = np.min((alpha / beta, .99))
            fx = tau * fz_ + (1 - tau) * fy_
            gx = tau * gz_ + (1 - tau) * gy_
            gx[m - 1] = -(torch.sum(w[:, None] * gx, axis=0) - w[m - 1] * gx[m - 1]) / w[m - 1]
            for l in range(m):
                logBx[l] = (fx[l][:, None] + gx[l][None, :] - C) / gamma
                logBx_stable = logBx[l] - torch.max(logBx[l])
                Bx_stable = torch.exp(logBx_stable)
                BB[l] = Bx_stable / torch.sum(Bx_stable)
                lse_logBx[l] = torch.logsumexp(logBx[l], axis=(0, 1))
            for l in range(m):
                if l == m - 1:
                    grad_g[lhat] = 0 * grad_g[lhat]
                    gz[l] = gz_[l] - alpha * grad_g
                    gy[l] = tau * gz[l] + (1 - tau) * gy_[l]
                    gz[lhat] = -(torch.sum(w[:, None] * gz, axis=0) - w[lhat] * gz[lhat]) / w[lhat]
                else:
                    grad_g = -w[l] * torch.sum(BB[lhat] - BB[l], axis=0)
                    gz[l] = gz_[l] - alpha * grad_g
                    gy[l] = tau * gz[l] + (1 - tau) * gy_[l]
                grad_f = -w[l] * (mu[l] - torch.sum(BB[l], axis=1))
                fz[l] = fz_[l] - alpha * grad_f
                fy[l] = tau * fz[l] + (1 - tau) * fy_[l]

                logBy = (fy[l][:, None] + gy[l][None, :] - C) / gamma
                lse_logBy = torch.logsumexp(logBy, axis=(0, 1))
                phix = -w[l] * (torch.sum(fx[l] * mu[l]) - gamma * lse_logBx[l])
                phiy = -w[l] * (torch.sum(fy[l] * mu[l]) - gamma * lse_logBy)
                cond_strong_s += (phiy - phix - torch.sum(grad_f[l] * (fy[l] - fx[l])) - torch.sum(
                    grad_g[l] * (gy[l] - gx[l]))
                                  - M * w[l] / 2 * (torch.sum((fy[l] - fx[l]) ** 2) + torch.sum(
                            (gy[l] - gx[l]) ** 2)))  # w[l] is correct?
            cond_strong = cond_strong_s + 0
            k = k + 1
        it = it + 1
        B = tau * BB + (1 - tau) * B
        if it % tic == tic - 1 or it == 1:
            nu = torch.sum(B[m - 1], axis=0)
            val = 0
            proj_val = 0
            feas_error = 0
            for l in range(m):
                val += w[l] * torch.sum(C * B[l])
                feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(B[l], axis=1)))
                                      + torch.sum(torch.abs(nu - torch.sum(B[l], axis=0))))
                Xe_feas = Round(B[l], muo[l], nu)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim:
                break
    return VALUES, FEAS, TIME, PROJVAL, nu.data.cpu().numpy()


# Accelerated Gradient Descent
def AGDdelta(C, mu, niter, tic, eps, w, delta, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    st = datetime.datetime.now()
    m = len(mu)
    N = len(mu[0])
    gamma = eps / (2 * np.log(N))  # eps/(2*np.log(N))
    muo = mu.clone()
    mu = (1 - eps / 8) * mu + eps / (8 * N)
    B = torch.ones(m, N, N) / N / N
    BB = B
    fx = torch.zeros((m, N))
    gx = torch.zeros((m, N))
    lse_logBx = torch.zeros(m)
    logBx = B.clone()
    fy = fx.clone()
    fz = fx.clone()
    gy = gx.clone()
    gz = gx.clone()
    grad_f = fx.clone()
    grad_g = gx.clone()
    alpha = 0
    beta = 0
    L = 1
    it = 0
    lhat = m - 1
    print("Starting AGD(torch) with backtracking")
    while it <= niter:
        cond_strong = 1
        fy_ = fy.clone()
        gy_ = gy.clone()
        fz_ = fz.clone()
        gz_ = gz.clone()
        beta_ = beta + 0
        M = L / 2
        k = 0
        cond_strong_s = 0
        while cond_strong > 0:
            M = 2 * M
            alpha = (1 + np.sqrt(1 + 4 * M * beta_)) / (2 * M)
            beta = beta_ + alpha
            tau = np.min((alpha / beta, .99))
            fx = tau * fz_ + (1 - tau) * fy_
            gx = tau * gz_ + (1 - tau) * gy_
            gx[m - 1] = -(torch.sum(w[:, None] * gx, axis=0) - w[m - 1] * gx[m - 1]) / w[m - 1]
            for l in range(m):
                logBx[l] = (fx[l][:, None] + gx[l][None, :] - C) / gamma
                Z = torch.exp(logBx[l])
                s, sold = 0, 1
                while abs(s - sold) > 1e-6:
                    boo = Z > s * delta / N / N
                    sold = s + 0
                    s = torch.sum(Z[boo]) / (1 - delta + delta / N / N * boo.sum())
                BB[l] = torch.clamp(Z / s, min=delta / N / N)
                lse_logBx[l] = torch.logsumexp(logBx[l], axis=(0, 1))
            for l in range(m):
                if l == m - 1:
                    grad_g[lhat] = 0 * grad_g[lhat]
                    gz[l] = gz_[l] - alpha * grad_g
                    gy[l] = tau * gz[l] + (1 - tau) * gy_[l]
                    gz[lhat] = -(torch.sum(w[:, None] * gz, axis=0) - w[lhat] * gz[lhat]) / w[lhat]
                else:
                    grad_g = -w[l] * torch.sum(BB[lhat] - BB[l], axis=0)
                    gz[l] = gz_[l] - alpha * grad_g
                    gy[l] = tau * gz[l] + (1 - tau) * gy_[l]
                grad_f = -w[l] * (mu[l] - torch.sum(BB[l], axis=1))
                fz[l] = fz_[l] - alpha * grad_f
                fy[l] = tau * fz[l] + (1 - tau) * fy_[l]

                logBy = (fy[l][:, None] + gy[l][None, :] - C) / gamma
                Z = torch.exp(logBy)
                s, sold = 0, 1
                while abs(s - sold) > 1e-6:
                    boo = Z > s * delta / N / N
                    sold = s + 0
                    s = torch.sum(Z[boo]) / (1 - delta + delta / N / N * boo.sum())
                logBy = torch.log(torch.clamp(Z / s, min=delta / N / N))

                lse_logBy = torch.logsumexp(logBy, axis=(0, 1))
                phix = -w[l] * (torch.sum(fx[l] * mu[l]) - gamma * lse_logBx[l])
                phiy = -w[l] * (torch.sum(fy[l] * mu[l]) - gamma * lse_logBy)
                cond_strong_s += (phiy - phix - torch.sum(grad_f[l] * (fy[l] - fx[l])) - torch.sum(
                    grad_g[l] * (gy[l] - gx[l]))
                                  - M * 2 * (torch.sum((fy[l] - fx[l]) ** 2) + torch.sum((gy[l] - gx[l]) ** 2)))
            cond_strong = cond_strong_s + 0
            k = k + 1
        it = it + 1
        B = tau * BB + (1 - tau) * B
        if it % tic == tic - 1 or it == 1:
            nu = torch.sum(B[m - 1], axis=0)
            val = 0
            proj_val = 0
            feas_error = 0
            for l in range(m):
                val += w[l] * torch.sum(C * B[l])
                feas_error += w[l] * (torch.sum(torch.abs(mu[l] - torch.sum(B[l], axis=1)))
                                      + torch.sum(torch.abs(nu - torch.sum(B[l], axis=0))))
                Xe_feas = Round(B[l], muo[l], nu)
                proj_val += w[l] * torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'proj_val', proj_val.item())
            if time / 1000 > Tlim:
                break
    return VALUES, FEAS, TIME, PROJVAL, nu.data.cpu().numpy()


## Mirror-Prox (to be fixed)
def MD(C, mu, weight, niter, tic, eps, Tlim=20000):
    VALUES = []
    FEAS = []
    TIME = []
    PROJVAL = []
    NU = []
    st = datetime.datetime.now()
    m = len(mu)
    N = len(mu[0])
    nu = torch.ones(N) / N
    X = torch.ones(m, N, N)
    for l in range(m):
        Bstable = -C / (eps / 4 / np.log(N))
        Bstable = Bstable / torch.sum(Bstable)
        X[l] = Bstable
    f = torch.zeros(m, N)
    g = torch.zeros(m, N)
    vf = torch.zeros(m, N)
    vg = torch.zeros(m, N)
    # shat = torch.zeros(N)
    U = torch.zeros(m, N, N)
    Xe = torch.zeros(m, N, N)
    fe = torch.zeros(m, N)
    ge = torch.zeros(m, N)
    nue = torch.zeros(N)
    maxC = torch.max(C)
    eta = 1 / (4 * maxC * np.sqrt(3 * N * np.log(N)))
    alpha = 2 * eta * torch.max(C) * N
    beta = 6 * maxC * eta * np.log(N)
    gamma = 3 * m * eta * np.log(N)
    lbda = 2 * maxC
    print("Starting Mirror prox")
    it = 0
    while it < niter:
        for l in range(m):
            vf[l] = f[l] + alpha * (torch.sum(X[l], axis=1) - mu[l])
            vg[l] = g[l] + alpha * (torch.sum(X[l], axis=0) - nu)
            vf[l] = torch.clamp(vf[l], min=-1, max=1)
            vg[l] = torch.clamp(vg[l], min=-1, max=1)
            aux = X[l] * torch.exp(-gamma * (C + lbda * (f[l][:, None] + g[l][None, :])))
            U[l] = aux / torch.sum(aux)
        aux = nu * torch.exp(beta * torch.sum(g, axis=0))
        s = aux / torch.sum(aux)
        # shat += s
        for l in range(m):
            f[l] = f[l] - alpha * (torch.sum(U[l], axis=1) - mu[l])
            g[l] = g[l] - alpha * (torch.sum(U[l], axis=0) - s)
            f[l] = torch.clamp(f[l], min=-1, max=1)
            g[l] = torch.clamp(g[l], min=-1, max=1)
            aux = X[l] * torch.exp(-gamma * (C + lbda * (vf[l][:, None] + vg[l][None, :])))
            X[l] = aux / torch.sum(aux)
        aux = nu * torch.exp(beta * torch.sum(vg, axis=0))
        nu = aux / torch.sum(aux)
        # phat = shat/(it+1)
        Xe = (1 - 1 / (it + 1)) * Xe + U / (it + 1)
        fe = (1 - 1 / (it + 1)) * fe + vf / (it + 1)
        ge = (1 - 1 / (it + 1)) * ge + vg / (it + 1)
        nue = (1 - 1 / (it + 1)) * nue + s / (it + 1)
        it = it + 1
        if it % tic == tic - 1 or it == 1:
            val = feas_error = proj_val = 0
            for l in range(m):
                feas_error += (torch.sum(torch.abs(mu[l] - torch.sum(Xe[l], axis=1)))
                               + torch.sum(torch.abs(nue - torch.sum(Xe[l], axis=0))))
                val += weight[l] * torch.sum(C * Xe[l])
                Xe_feas = Round(Xe[l], mu[l], nue)
                proj_val += weight[l] * torch.sum(C * Xe_feas)
            VALUES.append(val)
            FEAS.append(feas_error)
            end = datetime.datetime.now()
            time = (end - st).total_seconds() * 1000
            TIME.append(time)
            PROJVAL.append(proj_val.data.cpu().numpy())
            NU.append(nue.cpu().detach().numpy())
            print('iter', it, 'proj_val', proj_val.data.cpu().numpy())
            if time / 1000 > Tlim:
                break
    return VALUES, FEAS, TIME, PROJVAL, NU


#############################################################################
#####################  Other approaches  ####################################
#############################################################################

def project(X0, mu, nu):
    N = len(mu)
    return X0 + (mu[:, None] - torch.sum(X0, axis=1, keepdim=True)
                 + nu[None, :] - torch.sum(X0, axis=0, keepdim=True)
                 + (torch.sum(X0) - 1) / N) / N


def PR(C, mu, niter, tic, eps):
    VALUES = []
    FEAS = []
    TIME = []
    GAP = []
    PROJVAL = []
    st = datetime.datetime.now()
    N = len(C)
    m = len(mu)
    X = torch.ones((m, N, N)) / N ** 2
    Y = X.clone()
    X0 = X.clone()
    tauout = 1 / np.sqrt(torch.sum(C ** 2).cpu().numpy())
    tauout = tauout / 10
    it, beta, lhat = 0, 0, m - 1
    print("Starting Peaceman Rachford")
    while it <= niter:
        beta = 1 / (it + 1)
        X_ = torch.abs(X)
        for l in range(m):
            Y[l] = project(X_[l] - tauout * C, mu[l], torch.sum(X_[lhat], axis=0))
        X = (1 - beta) * X0 + beta * (2 * Y - X_)
        it = it + 1
        if it % tic == tic - 1 or it == 1:
            Xe = torch.clamp(X, min=0)
            nu = torch.sum(Xe[lhat], axis=0)
            val, feas_error, proj_val = 0, 0, 0
            for l in range(m):
                feas_error += (torch.sum(torch.abs(mu[l] - torch.sum(Xe[l], axis=1)))
                               + torch.sum(torch.abs(nu - torch.sum(Xe[l], axis=0))))
                val += torch.sum(C * Xe[l])
                Xe_feas = Round(Xe[l], mu[l], nu)
                proj_val += torch.sum(C * Xe_feas)
            VALUES.append(val.item())
            FEAS.append(feas_error.item())
            end = datetime.datetime.now()
            TIME.append(((end - st).total_seconds() * 1000))
            GAP.append(0)
            PROJVAL.append(proj_val.item())
            print('iter', it, 'pval', proj_val.item(), 'val', val.item(), 'error', feas_error.item())
    return VALUES, FEAS, TIME, GAP, PROJVAL, nu
