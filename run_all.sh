#!/bin/bash
# Set your Materials Project key first:  export MP_API_KEY=<your-key>

if [ -z "$MP_API_KEY" ]; then
    echo "ERROR: MP_API_KEY is not set. Get one at https://next-gen.materialsproject.org/api and export it."
    exit 1
fi

set -e
echo "Starting Materials Informatics Pipeline..."
echo "=========================================================="
echo "Running Stage 1: Data Collection & Substrate Screening"
echo "=========================================================="
python3 run_stage1_pipeline.py --use-api
echo "=========================================================="
echo "Running Stage 2: Feature Engineering & Model Evaluation"
echo "=========================================================="
python run_stage2_pipeline.py --top-n 120
echo "=========================================================="
echo "Running Stage 3: Multi-Objective Pareto Optimization"
echo "=========================================================="
python3 run_stage3_pipeline.py
echo "=========================================================="
echo "Running Stage 4: DOE Constraint Validation"
echo "=========================================================="
python3 run_stage4_validation.py
echo "=========================================================="
echo "Pipeline execution completed successfully!"
echo "Check the 'outputs/' and 'outputs_stage*/' directories for results."
echo "=========================================================="