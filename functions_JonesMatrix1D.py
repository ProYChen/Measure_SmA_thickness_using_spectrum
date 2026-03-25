import numpy as np
#import matplotlib.pyplot as plt
from scipy.optimize import minimize


def jones_matrix(gamma, phi_ext, phi_ord):
    
    jones = np.zeros((2,2), dtype = complex)
    
    cosine = np.cos(gamma)
    cossq = cosine*cosine
    
    sine = np.sin(gamma)
    sinsq = sine*sine
    
    ephie = np.exp(1j*phi_ext)
    ephio = np.exp(1j*phi_ord)
    
    jones[0][0] = cossq * ephie + sinsq * ephio
    jones[0][1] = cosine * sine * (ephie - ephio)
    jones[1][0] = jones[0][1]
    jones[1][1] = sinsq * ephie + cossq * ephio
    
    return jones


def find_gamma(n1,n2):
    
    #return np.arctan2(n1,n2)
    return np.arctan2(n2,n1)
    
def find_beta(n):
    
    return np.arccos(n)


def find_phi_ord(n_ord,wavelength,res):
    
    return (2.*np.pi*n_ord*res)/wavelength

def find_phi_ext(n_ext_beta,wavelength,res):
    
    return (2.*np.pi*n_ext_beta*res)/wavelength

def find_n_ext_beta(no,ne,beta):

    return no*ne/np.sqrt((no*np.sin(beta))**2+(ne*np.cos(beta))**2)


def calculation1(nx, ny, nz, wavelength, res, no, ne):
    J = np.zeros((2,2), dtype = complex)
    J[0, 0] = 1
    J[1, 1] = 1
    for i in range(len(nz)):
        gamma = find_gamma(nx[i], ny[i])
        beta = find_beta(nz[i])
        neb = find_n_ext_beta(no, ne, beta)
        phie = find_phi_ext(neb, wavelength ,res)
        phio = find_phi_ord(no, wavelength, res)
        J = np.dot(jones_matrix(gamma, phie, phio), J)
    return J


def jmimage(jms, p_angle, a_angle):
    polarizer = np.asarray(((np.cos(p_angle)**2,np.sin(p_angle)*np.cos(p_angle)),(np.sin(p_angle)*np.cos(p_angle),(np.sin(p_angle)**2))), dtype = complex)
    analyzer = np.asarray(((np.cos(a_angle)**2,np.sin(a_angle)*np.cos(a_angle)),(np.sin(a_angle)*np.cos(a_angle),(np.sin(a_angle)**2))), dtype = complex)

    
    Exy = np.dot(analyzer, np.dot(jms, polarizer))
    
    Ex = Exy[0][0] + Exy[0][1]
    Ey = Exy[1][0] + Exy[1][1]
    
    Int = Ex*np.conj(Ex)+Ey*np.conj(Ey)
    im = np.real(Int)/2
    
    return im

def generateDirectorField(L, Nz, alpha, theta, d1, d2, d3):
    z = np.linspace(0, L, Nz)
    dz = z[1] - z[0]

    phi = np.zeros(Nz)
    phi[z < d1] = (alpha - theta)/d1 * z[z < d1]
    phi[(z > d1) | (z < (d1 + d2))] = alpha
    phi[(z > (d1 + d2))] = alpha + (np.pi/2 + theta - alpha)/d3 * (z[(z > (d1 + d2))] - d1 - d2)

    nx = np.cos(phi)
    ny = np.sin(phi)
    nz = np.zeros(Nz)
    
    return nx, ny, nz, dz

def jms_spectrum(L, d1, d2, alpha, p_angle, a_angle, wavelength, no, ne):
    #L = 24.7e-6 #24.7 um

    #thickness of the first layer of nematic
    #d1 = 1e-6

    #thickness of the smectic layer
    #d2 = 22e-6

    #thickness of the second layer of nematic
    d3 = L - d1 - d2

    #x-axis in vertical, y-axis is horizontal
    #the first anchoring direction is theta
    #the director of the smectic layer is alpha

    theta = 0 #theta is the orientation of the anchoring direction of the first surface in the light path
    #alpha = np.pi/4

    Nz = 100
    nx, ny, nz, dz = generateDirectorField(L, Nz, alpha, theta, d1, d2, d3)

    #p_angle = np.pi/2
    #a_angle = 0
    I = []

    for i in range(len(wavelength)):
        J = calculation1(nx, ny, nz, wavelength[i], dz, no[i], ne[i])
        I.append(jmimage(J, p_angle, a_angle))

    return np.array(I)