# StationHitClassifier

## 🚀 About
This repository contains the results of a study on Graph Neural Network (GNN) for binary hit classification in the muon spectrometer of the [ATLAS experiment](https://atlas.cern/) based at CERN (Geneva, Switzerland). 
The work was carried out as part of a dedicated work package within the [Next Generation Trigger Project](https://nextgentriggers.web.cern.ch/), an initiative involving multiple LHC experiments funded by the Eric Schmidt foundation to explore innovative trigger solutions for future collider conditions. Our specific task focuses on improving the processing speed of muon tracking within the [ATLAS Event Filter](https://atlas.cern/Discover/Detector/Trigger-DAQ) to ensure efficient operation under the challenging high pile-up and increased bunch crossing rates expected at the High Luminosity LHC, while maintaining excellent trigger efficiency and event reconstruction quality.

## 📖 Quick Guide:

This guide provides an overview of the steps involved in generating data, configuring training settings, and exporting trained models to the ONNX format.

<details>
  <summary><b>Environment Setup</b></summary>
  <ul>
    <li><b>Conda Environment:</b> To replicate the environment used for model training on the lxplus cluster, you can find the dependency list in <a href="requirements.txt">requirements.txt</a>.</li>
    <li><b>Environment Creation Scripts:</b> For automated environment creation (especially useful on the CERN condor managed lxplus cluster), use the provided scripts:
      <ul>
        <li><a href="Classifier/HTCondor/create_conda_env.sh">create_conda_env.sh</a>:  Creates the Conda environment.</li>
        <li><a href="Classifier/HTCondor/submit_create_conda_run.sh">submit_create_conda_run.sh</a>: Used for submitting the script that creates the environment on lxplus (It takes more than one hour to build).</li>
      </ul>
    </li>
  </ul>
</details>

<details>
  <summary><b>Data Generation</b></summary>
  <ul>
    <li><b>Dataset Class:</b> Generate your training, validation, and testing datasets using the dedicated <a href="Classifier/data/MuonSpDataset.py">MuonSpDataset class</a>. This class is designed for efficient data handling.</li>
    <li><b>Data Generation Example:</b> For a practical demonstration of how to utilize the MuonSpDataset class to create data splits and generate smaller data samples useful for debugging, please refer to the <a href="Classifier/utils/create_GNN_data.py"> create_GNN_data.py </a> script.</li>
    <li><b>Normalization Statistics:</b> Our models offer the flexibility to integrate normalization directly into the model inference process. To enable this, you must first compute normalization statistics on your training data <b>before</b> commencing training. A detailed example of how to generate these statistics can be found in the <a href="Classifier/utils/generate_norm_stats.py">generate_norm_stats script</a>.</li>
  </ul>
</details>



<details>
  <summary><b>Configuration Files</b></summary>
  <ul>
    <li><b>Architecture-Specific Configurations:</b> To train any of the available model architectures, you need to configure a corresponding YAML configuration file. We provide optimized hyperparameter settings for the three most relevant architectures in the <a href="configs">configs directory</a>. These pre-defined configurations include carefully tuned parameters such as batch size, optimizer, loss function, number of layers, and node counts, tailored for each specific model.</li>
    <li><b>Configuration Parameters:</b> When using a predefined configuration file, you have the option to specify the path to your pre-computed <code>normalization_stats</code>. If you intend to use the model's internal normalization, provide the file path; otherwise, set this variable to <code>null</code>. Additionally, you <b>must</b> define the following path variables:
      <ul>
        <li><code>experiment_dir</code>: The path to the working directory where model checkpoints and other experiment-related files will be saved.</li>
        <li><code>train_path</code>: The path to your training data.</li>
        <li><code>val_path</code>: The path to your validation data.</li>
        <li><code>test_path</code>: The path to your test data.</li>
      </ul>
    </li>
  </ul>
</details>

<details>
  <summary><b>Train, Validate, and Test a Model</b></summary>
  <ul>
    <li>
      To train, validate, and test your model, navigate to the <code>StationHitClassifier</code> directory in your terminal and execute the following command:
      <pre><code>python -m Classifier.train_binary_GNN -ct path/to/your/config</code></pre>
      You can append the <code>-d</code> flag for a faster debugging run with reduced number of batches and disabled logging and checkpointing.
    </li>
    <li>
      The training script incorporates early stopping and learning rate scheduling using the <code>ReduceLROnPlateau</code> scheduler by default. Most training parameters, including the choice of optimizer and scheduler, can be configured through the specified configuration file. Additional optimizers and schedulers can be implemented within the <a href="Classifier/lightning/model_lightning_module.py">lighting module</a>.
    </li>
    <li>
      Multi-GPU training is supported for all models. To enable it, modify the <code>devices</code> argument in your configuration file:
      <ul>
        <li>Set <code>devices: -1</code> to utilize all available GPUs.</li>
        <li>Specify a list of GPU indices (e.g., <code>devices: [0, 1, 3]</code>) to use specific GPUs.</li>
      </ul>
    </li>
    <li>
      Training progress, validation metrics, and test results are automatically logged to <a href="https://www.comet.com/">Comet ML</a> if the <code>COMET_API_KEY</code> environment variable is properly configured in your runtime environment and the argument <code>use_comet: False/True</code> is set to True in your config file. If the environment variable is not set, a pytorch CSVLogger will instead log the same plots and metric locally in the <code>experiment_dir</code>.
    </li>
    <li>
      The logged information includes real-time training and validation metrics, final testing metrics, the complete configuration file used for the run, and relevant performance plots specifically for binary classification tasks.
    </li>
  </ul>
</details>

<details>
  <summary><b>HTConder Jobs</b></summary>
  <ul>
    <li>
  Before submitting a job, ensure you correctly set the following paths in the <a href="Classifier/HTCondor/ConfigRun.sh">ConfigRun.sh</a> file:
  <ul>
    <li><code>source path/to/your/conda/bin/activate</code>: Path to your Conda installation</li>
    <li><code>conda activate path/to/your/conda_env/torch_env/</code>: Path to your specific Conda environment</li>
    <li><code>cd path/to/StationHitClassifier</code>: Path to your cloned <code>StationHitClassifier</code> repository</li>
  </ul>
</li>

<li>
  <b>⚠️ Note:</b> Up until 2025, <code>lxplus</code> only supports job submission scripts from the <code>/afs</code> filesystem. Submissions from <code>/eos</code> are not supported.
</li>

<li>
  By default, the submission script requests one A100 GPU for a duration of one week. You can change the GPU type to H100 or request multiple GPUs by modifying the line <code>request_gpus = 1</code> in the <a href="Classifier/HTCondor/submit_ConfigRun.sh">submit_ConfigRun.sh</a> file. For additional configuration options, refer to the <a href="https://batchdocs.web.cern.ch/local/submit.html" target="_blank">CERN Batch System documentation</a>.
</li>

<li>
  To submit a job using a configuration file on <code>lxplus</code>, run:
  <pre><code>condor_submit submit_ConfigRun.sh -append ARGS="-c path/to/your/config/file.yaml"</code></pre>
</li>

  </ul>
</details>

<details>
  <summary><b>Hyperparameter Optimization</b></summary>
  <ul>
    <li>
      For advanced hyperparameter tuning or to explore potential parameter settings, please refer to the examples provided in the <a href="Classifier/optuna">optuna</a> directory. These examples demonstrate how to use the Optuna framework for efficient hyperparameter optimization.
    </li>
  </ul>
</details>

<details>
  <summary><b>Export to ONNX and Quantization</b></summary>
  <ul>
  <li>
  To export a trained model to ONNX—and optionally apply quantization for improved CPU inference—set the <code>checkpoint_path</code> variable in config yaml file used for training to the path of your Lightning checkpoint. Then, run the following command from within the <code>StationHitClassifier</code> directory:
  <pre><code>python -m Classifier.utils.export_quantize_ONNX -ct path/to/your/config -q</code></pre>
  To skip quantization, simply omit the <code>-q</code> flag.
  </li>
    <li>
  The <a href="Classifier/utils/export_quantize_ONNX.py">export_quantize_ONNX.py</a> script will:
  <ul>
    <li>Create an <code>onnx_benchmarking</code> directory next to your checkpoint file.</li>
    <li>Run inference on the test dataset (as specified in your training config), both before and after quantization.</li>
    <li>Save output results as PNG images and store both the full-precision and quantized ONNX model files.</li>
    </ul>
  </li>

  

  </ul>
</details>



## 🧠 Machine Learning Architectures for Muon Identification

This section outlines three distinct machine learning architectures evaluated for processing muon hits, prioritizing performance, model size, and compatibility with the ONNX C++ API available within the ATLAS software framework (ATHENA) for integration into the event filter and reconstruction.

<details>
<summary><b>EdgeConvolution Model: Balanced Performance and ONNX Compatibility</b></summary>
  <ul>
    <li>The EdgeConvolution Model, inspired by the <a href="https://arxiv.org/abs/1801.07829">Dynamic Graph CNN for Learning on Point Clouds</a> paper, serves as a robust and versatile architecture. While it may not achieve the absolute best performance or the smallest size among the evaluated models, it offers a compelling balance between these factors and, crucially, exhibits compatibility with the ONNX framework and its quantization functionalities. This ONNX compatibility was a primary design consideration, given the intended deployment within the ATLAS trigger chain.</li>
    <li>
    The native PyTorch Geometric implementation of EdgeConv relies on operations not yet supported by ONNX. To overcome this limitation, a custom implementation of the EdgeConv layers was developed and can be found in <a href="Classifier/models/Layers_and_Blocks.py">Layers_and_Blocks.py</a>. While this custom implementation incurs an acceptable performance trade-off compared to the baseline, it enables the essential ONNX export and deployment.</li>
  </ul>
  <div align="center">
    <img src="images/EdgeConv.png" width="400" height="500" alt="EdgeConvolution Model Architecture">
  </div>
</details>

<details>
<summary><b>Stacked Edge Convolution Graph Attention Model: High Offline Performance and Speed</b></summary>
  <ul>
    <li>This model represents an idealized exploration focused on maximizing offline classification performance (AUC) and speed while maintaining a relatively small model size. It leverages a stacked architecture incorporating elements from both the <a href="https://arxiv.org/abs/1801.07829">Dynamic Graph CNN for Learning on Point Clouds</a> and the <a href="https://arxiv.org/abs/1710.10903">Graph Attention Networks</a> papers.</li>
    <li>
    Unfortunately, the native PyTorch Geometric implementation of this architecture utilizes operations that currently prevent ONNX export, hindering its deployment within the existing ATLAS trigger reconstruction chain. Attempts were made to resolve this compatibility issue through the development of custom layers aimed at replicating the baseline behavior. However, these custom implementations have not yet achieved comparable performance, resulting in a performance reduction of approximately 10-15% compared to the original baseline.</li>
  </ul>
  <div align="center">
    <img src="images/StackedEdgeConvGAT.png" width="400" height="500" alt="Stacked Edge Convolution Graph Attention Model Architecture">
  </div>
</details>

<details>
<summary><b>Multi-Headed Stacked Edge Convolution Flash Attention Model: Optimized for AUC and Size</b></summary>
  <ul>
    <li>Following extensive investigation into message-passing-based architectures, exploration shifted towards pure Transformer-based models. While these architectures appear better suited for capturing global relationships rather than node-level graph representations in this specific application, this exploration yielded a valuable hybrid architecture.</li>
    <li>This Multi-Headed Stacked Edge Convolution Flash Attention Model achieves comparable performance to the EdgeConv workhorse model while being significantly smaller (approximately six times smaller). This size reduction is achieved by employing custom-built multi-headed EdgeCNN layers. These layers enable the network to apply message passing selectively to specific sensitivity regions within the Fourier encoding of the input data. Furthermore, the attention mechanism closely mirrors the standard attention mechanisms found in Transformer models, allowing for the utilization of native PyTorch Flash Attention implementations, contributing to efficiency.</li>
  </ul>
  <div align="center">
    <img src="images/MultiheadGNNAttention.png" width="400" height="500" alt="Multi-Headed Stacked Edge Convolution Flash Attention Model Architecture">
  </div>
</details>


### 🌈 Fourier Encoding

All architectures in this repository leverage a continuous "Fourier encoding" as a crucial second step after input data normalization. This encoding, while conceptually similar to positional encodings used in Large Language Models (LLMs), distinguishes itself by having no learnable parameters or constraints related to sequence length or training data specifics.

Instead, for each continuous input feature, the Fourier encoding maps it into a higher-dimensional space using sine and cosine functions with exponentially increasing divisors. The underlying intuition is that this transformation enhances the network's sensitivity to minute variations within the continuous input features. Furthermore, this encoding scheme facilitates the use of larger latent spaces in conjunction with residual connections without sacrificing information.

Extensive experimentation comparing this Fourier encoding against alternatives, including learnable linear embeddings, encodings closely resembling positional encodings with learnable parameters, and hybrid approaches, consistently demonstrated the superior performance of the presented simplistic Fourier encoding.

Remarkably, the application of this encoding consistently yielded an approximate **2.5% gain in performance in AUC**, particularly for architectures employing residual connections.

The Fourier encoding can be mathematically expressed as:
<div align="center">
    <img src="images/fourier_encoding.png" width="800">
</div>



<!-- The Fourier encoding can be mathematically expressed as:

$\qquad \text{fourier\_encode}(x, \mathcal{S}, b) = \text{concat} \left( \left[ \sin\left(\frac{x}{b^s}\right) \right]_{s \in \mathcal{S}}, \left[ \cos\left(\frac{x}{b^s}\right) \right]_{s \in \mathcal{S}}, \text{dim}=-1 \right)$ -->

where:
* $\mathcal{S}$ represents a list of Fourier scales (integers).
* $b$ denotes the Fourier base (a single integer).

For a concrete implementation, please refer to the code <a href="Classifier/models/Encodings_Normalization.py">here</a>.

## 👩‍🔬 Research Principles

To ensure a fair and rigorous comparison across all model groups, the following research principles were adhered to:

* **Systematic Hyperparameter Optimization:** Each model group underwent a comprehensive hyperparameter optimization process using the [Optuna](https://optuna.readthedocs.io/en/stable/) framework. Each group was allocated one week of runtime on an NVIDIA A100 GPU for this tuning.
* **Extensive Feature and Graph Studies:** Significant effort was dedicated to in-depth investigations of feature selection strategies and graph construction methodologies.
* **Inference Optimization:** We explored pruning and quantization techniques to enhance the inference speed of the models. 

## 🏭 Development Principles

This project adheres to the following development principles to ensure maintainability, reproducibility, and flexibility:

* **Configuration-Driven:**
    * All critical hyperparameters and training configurations for training, validation, and testing scripts, as well as model classes, are managed through YAML configuration files.
    * A single YAML file encapsulates both training parameters and the model architecture for each training run.
    * This design choice guarantees the reproducibility of machine learning experiments by clearly defining all settings.

* **Modular Training with PyTorch Lightning:**
    * Training, testing, and validation pipelines are built using a 100% modular [PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/) framework.
    * Combined with the configuration files, this enables significant flexibility in utilizing various callbacks, learning rate schedules, and multi-GPU training setups with zero code changes.

* **Optional Experiment Tracking with Comet ML:**
    * [Comet ML](https://www.comet.com/) is integrated as a default yet optional platform for logging and monitoring machine learning experiments.
    * Experiment tracking can be easily disabled by not configuring your Comet API key as an variable at runtime, providing flexibility for users who prefer alternative tools or local runs.

* **Automated Code Quality and Consistency:**
    * The GitHub repository is configured to automatically enforce code formatting upon each commit using the [Black](https://black.readthedocs.io/en/stable/the_black_code_style/index.html) code style, enhancing code readability and maintainability.
    * Furthermore, [mypy](https://mypy-lang.org/) is employed as a type checking hook to improve code reliability and reduce potential errors.
    * [autoflake](https://pypi.org/project/autoflake/) is integrated to automatically remove unused imports, contributing to improved code efficiency.

* **Rigorous Modularization and Execution:**
    * A strong emphasis is placed on modularity across all class imports, promoting code organization and reusability.
    * To execute any script within the repository, please use the following consistent invocation method: `python -m Classifier.<path_to_script>`. This ensures proper module resolution and execution within the project structure.

## 💭 Challenges during Development

* **Compatibility with ATLAS Particle Reconstruction Software (Athena):**
    * A significant hurdle was designing Graph Neural Network (GNN) and Attention-based architectures compatible with the ONNX (Open Neural Network Exchange) standard, as we use the pytorch API for ONNX to export models and run inference in Athena C++ code. 
    * Many state-of-the-art GNN architectures, often implemented in PyTorch Geometric, utilize operations not directly supported by ONNX. This discrepancy between cutting-edge research and deployment constraints posed a major challenge.
    * To overcome this, we implemented custom message-passing layers for certain models to ensure ONNX exportability. While these custom layers resulted in a slight performance trade-off compared to the baseline PyTorch Geometric implementations, they still outperformed alternative technologies inherently compatible with ONNX.

* **Pure Binary Classification Performance (AUC and Rejection Rate):**
    * Achieving initial reasonable performance metrics, such as Area Under the ROC Curve (AUC) and rejection rate, through hyperparameter optimization and leveraging existing research, was done using the Pytorch geometric framework
    * However, the primary difficulty lay in translating this performance to an ONNX-compatible model. The compatibility issues between PyTorch Geometric and ONNX became the central bottleneck, hindering the direct deployment of high-performing architectures.

* **Inference Speed:**
    * Given the intended deployment within the ATLAS experiment's trigger framework, inference speed is a critical requirement alongside classification performance.
    * Considerable effort was invested in techniques such as model pruning, quantization, and the exploration of novel model architectures specifically designed to optimize inference speed within the constraints of the ONNX format and the ATLAS environment.


## :handshake:  Contributing
* [Davide Di Croce](https://github.com/davidedicroce)
* [Lukas Heinrich](https://github.com/lukasheinrich)
* [Johannes Junggeburth](https://github.com/junggjo9)
* [Edward Moyse](https://github.com/EdwardMoyse)
* [Mark Owen](https://github.com/mark-owen)
* [Jonathan Renusch](https://github.com/jonathanrenusch)

## :raised_hands: Acknowledgements:
* This work is part of the workpackage 2.5 within the [Next Generation Trigger](https://nextgentriggers.web.cern.ch/) Project at CERN, supported by the [Schmidt foundation](https://tsffoundation.org/)
  
