import os, sys
import sys
import numpy as np
import subprocess
import time


if __name__ == "__main__":

   # path = '/home/rocha/source/FOSSIL/build/estudo_berilo_uq_kl_variando_lkl/'

   inicio = time.time()
   # pre-defined inputs   
   ns = 500
   lkl = 0.5

   # print(f"Rodando analise para {ns} amostras STRONG FOAM")
   # for i in range(ns):
   #    cmd = f"../FOSSIL -p input_strong_{i}.prm"
   #    subprocess.run(cmd, shell=True)

   print(f"Rodando analise para {ns} amostras WEAK FOAM")
   for i in range(ns):
      cmd = f"../../FOSSIL -p input_weak_{i}.prm"
      subprocess.run(cmd, shell=True)


   fim = time.time()
   tempo_total = fim - inicio
   print("Tempo total de execução:", tempo_total, "s")
