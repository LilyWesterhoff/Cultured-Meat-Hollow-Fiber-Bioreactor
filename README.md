# Modelling Continuous Cell Harvest from a Hollow Fiber Bioreactor

This Streamlit application models "best-case" scenario continuous harvest of suspended cells in a hollow-fiber bioreactor, providing an interactive interface that allows users to specify bioreactor and cell parameters, solve for pressure, velocity, and concentration profiles, and generate visualizations.

## Features

- Interactive parameter adjustment for bioreactor and cell parameters
- Real-time calculation of pressure, velocity, and concentration profiles
- Visualization of results

## Requirements

- **Python 3.11–3.13**. The package versions pinned in `requirements.txt` are compatible with these Python versions. If you don't have one of them, download it from [python.org](https://www.python.org/downloads/).

## Installation

1. Clone this repository:
   ```
   git clone https://github.com/LilyWesterhoff/Cultured-Meat-Hollow-Fiber-Bioreactor.git
   cd Cultured-Meat-Hollow-Fiber-Bioreactor
   ```

2. Create a virtual environment and install dependencies:

   **macOS / Linux**
   ```bash
   python3.13 -m venv venv  # Use Python 3.11–3.13
   source venv/bin/activate
   pip install -r requirements.txt
   ```

   **Windows** (Command Prompt or PowerShell)
   ```
   py -3.13 -m venv venv  # Use Python 3.11–3.13
   venv\Scripts\activate
   pip install -r requirements.txt
   ```

## Running the App

Start the Streamlit app:
```
streamlit run solve_pmm_model.py
```

The app will be available at http://localhost:8501

## License

[MIT License](LICENSE)
