# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 17:40:14 2026

@author: alejo
"""

#%% Librerías
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from scipy import signal as sig
import scipy.io as sio
#from scipy.io.wavfile import write

#%%  Módulo en veces y Fase desenvuelta
fs = 1000      # Frecuencia de muestreo en Hz
# wp = 70       # Banda de paso en Hz
# ws = 100      # Banda de atenación en Hz
gpass = 1     # Atenuación máxima permitida en banda de paso (dB)
gstop = 40    # Atenuación mínima requerida en banda de stop (dB)

# Para un filtro pasa banda (diseno de plantilla)
ws1 = .1
wp1 = .5 
ws2 = 45
wp2 = 35

wp = [wp1, wp2]
ws = [ws1, ws2] 

ftype = 'butter'
#ftype = 'cheby1'
#ftype = 'cheby2'
#ftype = 'cauer'

# b_coeffs, a_coeffs = sig.iirdesign(wp, ws, gpass/2, gstop/2, fs=fs, analog=False, ftype= ftype, output='ba')
# taps = b_coeffs.shape[0]

#ftype = 'cauer' # Recordá descomentar el tipo de filtro que quieras usar

sos = sig.iirdesign(wp, ws, gpass, gstop, fs=fs, analog=False, ftype=ftype, output='sos')

#AHORA USO LA FUNCION FILTFILT, USO FUNCION IIR PERO DIVIDO GPASS Y GSTOP POR 2
#filtfilt va a hacer dos filtrados

sos_ff_butt = sig.iirdesign(wp, ws, gpass/2, gstop/2, fs=fs, analog=False, ftype=ftype, output='sos')
sos_ff_cauer = sig.iirdesign(wp, ws, gpass/2, gstop/2, fs=fs, analog=False, ftype='cauer', output='sos')
sos_ff_cheby2 = sig.iirdesign(wp, ws, gpass/2, gstop/2, fs=fs, analog=False, ftype='cheby2', output='sos')



# Nota: Quitamos la variable 'taps' porque ya no tenemos un vector directo b_coeffs.


#quiero mucha resolucion entre wp1 y ws1, asi gano detalle
#armo una grilla de evaluacion a medida, junto muchos puntos en la zona donde me interesa

###################################
#######GRILLA PERSONALIZADA########
###################################

ww = np.concat([np.logspace(start = -2,stop = 0.1, num = 500), 
               np.linspace(start=1.26,stop = 35, num = 200), 
               np.logspace(start = 1.55,stop = 1.65, num = 300),
               np.linspace(start=46,stop = fs//2, num = 50)])

# Respuesta en frecuencia (w saldrá en Hz por usar fs=fs)
# w, h = sig.freqz(b_coeffs, a_coeffs, worN=ww, fs=fs)

w, h = sig.sosfreqz(sos, worN=ww, fs=fs)

fig, ax1 = plt.subplots(tight_layout=True)
ax1.set_title("Respuesta en Frecuencia del Filtro IIR ")

# Gráfico del Módulo (En veces de forma lineal)
ax1.plot(w, abs(h), 'C0', label='Módulo')
ax1.set_ylabel("Módulo [Veces]", color='C0')
ax1.set_xlabel("Frecuencia [Hz]")
# ax1.set_xlim(0, fs/2) # El límite físico es Nyquist (fs/2)
ax1.tick_params(axis='y', labelcolor='C0')
ax1.grid(True)

# Gráfico de la Fase (En radianes)
ax2 = ax1.twinx()
phase = np.unwrap(np.angle(h)) 
ax2.plot(w, phase, 'C1', label='Fase')
ax2.set_ylabel('Fase [rad]', color='C1')
ax2.tick_params(axis='y', labelcolor='C1')

plt.show()
#%% DISEÑO DE FIRS

#numero bajo de taps(busco que sea mas alto que los IIR)


numtaps = 1801 #es tipo 2, cantidad de coef par, el retardo es no entero

demora = (numtaps - 1 ) //2 #division entera
#Èsi numtaps = 1801 nos aseguramos el retardo entero 1801-1/2
#gains = 10**((-1)*np.array([gstop ,gstop,gpass,gpass,gstop,gstop])/20)
gains = np.array([0 ,0,1,1,0,0])

#if numtaps %2 == 0:
    
 #   gains[-1] = 0.

b_win = sig.firwin2(numtaps,freq=np.array([0.,ws1,wp1,wp2,ws2,fs//2]),
                            gain= gains,window = 'boxcar',
                            fs=fs)
w,h = sig.freqz(b_win,worN = ww, fs = fs)

ceros,polos,k = sig.tf2zpk(b_win, a = 1)

#%% Ejemplo 2: Respuesta con Módulo en Decibeles [dB] e índices alineados
# Usamos las mismas variables calculadas arriba

#w, h = sig.sosfreqz(sos, worN=ww, fs=fs)

fig, ax1 = plt.subplots(tight_layout=True)
ax1.set_title('Respuesta en Frecuencia Digital (Escala dB)')

# Magnitud en dB
ax1.plot(w, 20 * np.log10(abs(h)), 'b')
ax1.set_ylabel('Amplitud [dB]', color='b')
ax1.set_xlabel('Frecuencia [Hz]')
# ax1.set_xlim(0, fs/2)
# ax1.set_ylim([-60, 5]) # Ajustado el límite inferior para apreciar la caída
ax1.tick_params(axis='y', labelcolor='b')
ax1.grid(True)

# Fase desenvuelta
ax2 = ax1.twinx()
phase = np.unwrap(np.angle(h))
ax2.plot(w, phase, 'g')
ax2.set_ylabel('Fase [rad]', color='g')
ax2.tick_params(axis='y', labelcolor='g')

# Alinear la cantidad de grillas (ticks) de ambos ejes para que se vea prolijo
nticks = 6
ax1.yaxis.set_major_locator(ticker.LinearLocator(nticks))
ax2.yaxis.set_major_locator(ticker.LinearLocator(nticks))
ax2.grid(True, linestyle='--', alpha=0.5)

plt.show()

# =============================================================================
# DIAGRAMA DE POLOS Y CEROS
# =============================================================================
fig_sys = plt.figure(figsize=(12, 5), tight_layout=True)

# Panel Izquierdo: Plano Z
ax_z = fig_sys.add_subplot(1, 2, 1)

# Calcular polos y ceros
#ceros, polos, k = sig.sos2zpk(sos)

# Dibujar el círculo unitario
circulo = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='--', linewidth=1.5)
ax_z.add_artist(circulo)

# Graficar ceros (o) y polos (x)
ax_z.plot(np.real(ceros), np.imag(ceros), 'bo', markersize=8, fillstyle='none', label='Ceros')
ax_z.plot(np.real(polos), np.imag(polos), 'rx', markersize=8, mew=2, label='Polos')

ax_z.axhline(0, color='black', linewidth=0.5)
ax_z.axvline(0, color='black', linewidth=0.5)
ax_z.set_title('Diagrama de Polos y Ceros (Plano z)')
ax_z.set_xlabel('Parte Real')
ax_z.set_ylabel('Parte Imaginaria')
ax_z.axis('equal')
ax_z.set_xlim([-1.2, 1.2])
ax_z.set_ylim([-1.2, 1.2])
ax_z.grid(True, alpha=0.5)
ax_z.legend()

# =============================================================================
# DIAGRAMA DE RETARDO DE GRUPO
# =============================================================================
# Panel Derecho: Retardo de Grupo
ax_gd = fig_sys.add_subplot(1, 2, 2)

# Calcular el retardo de grupo usando scipy
# sos2tf convierte la matriz sos a polinomios b, a solo para el cálculo rápido del retardo
# w_gd, gd = sig.group_delay(sig.sos2tf(sos), w=1024, fs=fs)

gd = -np.diff(phase)/np.diff(2*np.pi*ww/fs) #lo escalamos a radianes
gd = np.append(gd[0], gd)

ax_gd.plot(ww, gd, 'm', linewidth=2)
ax_gd.set_title('Retardo de Grupo (Group Delay)')
ax_gd.set_xlabel('Frecuencia [Hz]')
ax_gd.set_ylabel('Retardo [Muestras]')
ax_gd.set_xlim(0, fs/2)
ax_gd.set_ylim(0, 1.1*np.max(gd))
ax_gd.grid(True, alpha=0.5)

plt.show()

# =============================================================================
# BLOQUE DE PLOT CON PLANTILLA DE DISEÑO (SOMBRADA)
# =============================================================================

fig, ax1 = plt.subplots(figsize=(12, 5), tight_layout=True)
ax1.set_title("Frequency Response of IIR Filter (SOS Structure)")

# 1. Dibujar la curva del filtro original (Magnitud en dB)
ax1.plot(w, 20 * np.log10(np.abs(h)), 'b', linewidth=1.8, label='Filtro diseñado')

# 2. Sombreado de la Plantilla (Zonas prohibidas / tolerancias)
# Piso y techo visual del gráfico para los rellenos
piso_grafico = -125
techo_grafico = 10

# --- Banda de parada 1 (0 a ws1) ---
ax1.fill_between([0, ws1], -gstop, techo_grafico, color='green', alpha=0.15, label='Plantilla')
ax1.plot([0, ws1], [-gstop, -gstop], 'k--', linewidth=1, alpha=0.7) # Línea de trazo límite

# --- Banda de paso (wp1 a wp2) ---
# Zona inferior (Atenuación máxima permitida)
ax1.fill_between([wp1, wp2], piso_grafico, -gpass, color='green', alpha=0.15)
ax1.plot([wp1, wp2], [-gpass, -gpass], 'k--', linewidth=1, alpha=0.7)
# Zona superior (Margen por encima de 0dB, ej: 3dB para evitar rizado excesivo)
ax1.fill_between([wp1, wp2], 3, techo_grafico, color='green', alpha=0.15)
ax1.plot([wp1, wp2], [3, 3], 'k--', linewidth=1, alpha=0.7)

# --- Banda de parada 2 (ws2 a Nyquist) ---
ax1.fill_between([ws2, fs/2], -gstop, techo_grafico, color='green', alpha=0.15)
ax1.plot([ws2, fs/2], [-gstop, -gstop], 'k--', linewidth=1, alpha=0.7)

# Líneas verticales que delimitan los saltos de las bandas
ax1.axvline(ws1, color='k', linestyle=':', alpha=0.5)
ax1.axvline(wp1, color='k', linestyle=':', alpha=0.5)
ax1.axvline(wp2, color='k', linestyle=':', alpha=0.5)
ax1.axvline(ws2, color='k', linestyle=':', alpha=0.5)

# 3. Configuración estricta de límites y estética
ax1.set_ylabel('Amplitude in dB', color='b')
ax1.set_xlabel('Frequency [Hz]')
ax1.set_xlim(0, fs/2)
ax1.set_ylim([piso_grafico, techo_grafico]) 

ax1.grid(True, which='both', linestyle='-', alpha=0.4)
ax1.legend(loc='lower right')

plt.show()

#%%


##################
# Lectura de ECG #
##################

#fs_ecg = 1000 # Hz

##################
## ECG con ruido
##################

# para listar las variables que hay en el archivo
#io.whosmat('ECG_TP4.mat')
mat_struct = sio.loadmat('./Facultad Alejo/APS/pdstestbench/ECG_TP4.mat')

ecg_one_lead = mat_struct['ecg_lead'].flatten() #lo aplanamos
cant_muestras = len(ecg_one_lead)



# plt.figure()
# plt.plot(hb_1)

# plt.figure()
# plt.plot(hb_2)

#Procesar ecg

yy = sig.sosfilt(sos, ecg_one_lead)
ECG_f_butt = sig.sosfiltfilt(sos_ff_butt, ecg_one_lead)
ECG_f_cauer = sig.sosfiltfilt(sos_ff_cauer, ecg_one_lead)


ECG_f_win = sig.lfilter(b_win,1., ecg_one_lead)


b_win
plt.figure()
plt.plot(ecg_one_lead)
plt.plot(yy)
plt.plot(ECG_f_butt)


###################################
#%% Regiones de interés sin ruido #
###################################
 
regs_interes = (
        [4000, 5500], # muestras
        [10e3, 11e3], # muestras
        )
 
for ii in regs_interes:
   
    # intervalo limitado de 0 a cant_muestras
    zoom_region = np.arange(np.max([0, ii[0]]), np.min([cant_muestras, ii[1]]), dtype='uint')
   
    plt.figure()
    plt.plot(zoom_region, ecg_one_lead[zoom_region], label='ECG', linewidth=2)
    plt.plot(zoom_region, ECG_f_butt[zoom_region], label='Butterworth')
    #plt.plot(zoom_region, ECG_f_cauer[zoom_region], label='Cauer')
    #plt.plot(zoom_region, ECG_f_cheby2[zoom_region], label='Cheby2')
    plt.plot(zoom_region, ECG_f_win[zoom_region + demora], label='FIR Window')
   
    plt.title('ECG filtering example from ' + str(ii[0]) + ' to ' + str(ii[1]) )
    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')
   
    axes_hdl = plt.gca()
    axes_hdl.legend()
    axes_hdl.set_yticks(())
           
    plt.show()
 
###################################
#%% Regiones de interés con ruido #
###################################
 
regs_interes = (
        np.array([5, 5.2]) *60*fs, # minutos a muestras
        np.array([12, 12.4]) *60*fs, # minutos a muestras
        np.array([15, 15.2]) *60*fs, # minutos a muestras
        )
 
for ii in regs_interes:
   
    # intervalo limitado de 0 a cant_muestras
    zoom_region = np.arange(np.max([0, ii[0]]), np.min([cant_muestras, ii[1]]), dtype='uint')
   
    plt.figure()
    plt.plot(zoom_region, ecg_one_lead[zoom_region], label='ECG', linewidth=2)
    plt.plot(zoom_region, ECG_f_butt[zoom_region], label='Butterworth')
    #plt.plot(zoom_region, ECG_f_cauer[zoom_region], label='Cauer')
    #plt.plot(zoom_region, ECG_f_cheby2[zoom_region], label='Cheby2')
    #plt.plot(zoom_region, ECG_f_butt[zoom_region], label='')
    plt.plot(zoom_region, ECG_f_win[zoom_region + demora], label='FIR Window')
   
    plt.title('ECG filtering example from ' + str(ii[0]) + ' to ' + str(ii[1]) )
    plt.ylabel('Adimensional')
    plt.xlabel('Muestras (#)')
   
    axes_hdl = plt.gca()
    axes_hdl.legend()
    axes_hdl.set_yticks(())
           
    plt.show()