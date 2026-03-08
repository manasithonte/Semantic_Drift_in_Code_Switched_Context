Semantic Drift in Code-Switched Contexts: Correlation with Higher Error Rates in Bilingual NER  
    
This project investigates the influence of semantic drift on token-level NER performance within multilingual models. We assess five models including mBERT, XLM-R, RemBERT, DeBERTa-V3-Base, and a BiLSTM baseline using the LinCE code-switching dataset, and we analyze how shifts in embeddings between languages are associated with NER inaccuracies.

* Project Structure

  ├── XLM\_R/                         \# XLM-R training & inference \+ Spa-Eng / Hin-Eng outputs

  ├── RemBERT/                   \# RemBERT training & inference \+ outputs

  ├── BiLSTM/                       \# BiLSTM baseline \+ outputs

  ├── DEBERTA-V3-BASE/   \# DeBERTa-V3-Base training & inference \+ outputs

  ├── M\_bert/                         \# mBERT training & inference \+ outputs

  └── comparative-analysis.ipynb  \# Full drift, error, correlation, and visualization notebook

* Each model folder contains:  
  * A training/inference script\*\* (\`\*.py\`)  
  * Result folders with predictions, embeddings, drift scores, and error rates

* Core Components  
  * 1\. NER Model Training  
    Each script loads LinCE data, tokenizes, trains the NER model, and outputs:  
    \- Gold & predicted tags    
    \- Contextual embeddings    
    \- Token \+ language metadata    
      
  * 2\. Semantic Drift Calculation\*\*  
    For bilingual tokens:  
    

  Saved as \`drift\_scores.csv\`.  
  * 3\. Token‑Level Error Rate

  Saved as \`token\_error\_rates.csv\`.


  * 4\. Drift–Error Correlation  
    Pearson correlation quantifies how strongly drift predicts NER mistakes.    
    Merged drift/error results in \`drift\_vs\_error.csv\`.  
      
  * 5\. Visualization  
    Generated in \`comparative-analysis.ipynb\`:  
    \- Drift–error scatter    
    \- Binned drift curves    
    \- Drift distribution    
    \- Entity‑type accuracy    
    \- Correlation bar charts    
    

* How to Run  
  Run individual models:


python \<model\_folder\>/\<model\_script\>.py

* ### Run Full Analysis

To view visualizations and correlation data:

1. Ensure all model outputs are generated.  
2. Open the Jupyter Notebook:

   jupyter notebook comparative-analysis.ipynb

