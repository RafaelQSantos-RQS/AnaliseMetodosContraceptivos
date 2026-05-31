#!/bin/bash

# Prerequisites: pandoc, tectonic

echo "[INFO] Compiling report..."
pandoc docs/relatorio_final.md -s -o docs/relatorio_final.pdf --pdf-engine=tectonic

echo "[INFO] Compiling presentation..."
pandoc docs/apresentacao.md -t beamer -o docs/apresentacao.pdf --pdf-engine=tectonic
