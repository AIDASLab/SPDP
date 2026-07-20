git submodule update --init --recursive
source Init_spdp.sh

curl -LsSf https://astral.sh/uv/install.sh | sh
deactivate
conda deactivate
bash
uv venv .venv --clear --python 3.11
source .venv/bin/activate
uv pip install -r requirements.txt

# Install SPDP
cd $SPDP_HOME/TEAL
uv pip install -e .
uv pip install -e ".[eval]" --no-build-isolation

# Install SPDP_KERNEL
cd $SPDP_HOME/extension-pytorch/

cd csrc/spdp-kernel && source Init_SPDP_kernel.sh
cd $SPDP_KERNEL_HOME/third_party/sputnik && git apply ../sputnik.patch

cd $SPDP_KERNEL_HOME/third_party/
source build_sputnik.sh

cd $SPDP_KERNEL_HOME/third_party/
source prepare_cusparselt.sh

cd $SPDP_KERNEL_HOME/kernel_benchmark && source test_env
source make_all.sh

cd $SPDP_HOME/extension-pytorch
uv pip install --no-build-isolation -e .

# Install hf transformer binded w/ SPDP_KERNEL
cd $SPDP_HOME/transformers-spdp/
uv pip install -e .[torch]


# Optional: login to Hugging Face before downloading gated models.
# huggingface-cli login

# # To commit, use below.
# git checkout main
