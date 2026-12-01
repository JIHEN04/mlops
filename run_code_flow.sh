#!/bin/bash

#!/bin/bash
cd /home/jihen/ml_project || exit 1
export PREFECT_API_URL="http://127.0.0.1:4200/api"
echo "=== Lancement $(date) ===" >> logs/cron_code.log
./venv/bin/python pipeline_prefect.py --flow code >> logs/cron_code.log 2>&1
