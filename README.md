\# Windows Security Log Analyzer



\## Project Purpose

The main goal of the program is the asynchronous analysis of Windows security and system logs and the detection of structural anomalies within them. The application is designed as an efficient data pipeline serving as a testbed for unsupervised machine learning in on-the-fly log processing.



\## What is it about?

The program automates the process of reviewing massive system log files. Instead of relying on manual searches for known attack signatures, the system passes events through an Isolation Forest model that evaluates how much a given log deviates from the average, standard system behavior.



\## How does it work?

The application carries out the process in three main steps:



1\. \*\*Data Extraction:\*\* The program dynamically selects a reader based on the file extension. Next, the `RegexParser` module breaks down the text using regular expressions, passing prepared dataframe to the feature extractor class.

2\. \*\*Multithreaded Processing:\*\* The architecture relies on the `threading` module and thread-safe queues. Data processing and loading occur in the background, ensuring smooth operation of the Terminal User Interface (TUI) without the risk of it freezing during heavy computations.

3\. \*\*Detection:\*\* The system operates in a two-phase pipeline. First, it fits the Isolation Forest model on an initial, predefined batch of logs to establish a baseline of normal activity. Once trained, it seamlessly transitions to evaluating the remaining data stream on the fly. The algorithm does not look for specific viruses but isolates structurally unusual events, flagging them as potential anomalies.



\## Project Status / Effectiveness

The program currently serves as an engineering prototype and a proof-of-concept for the data pipeline. The application flawlessly executes the data flow, feature extraction, and model scoring. While the accurate detection of real-world anomalies requires further model calibration and high-quality training datasets, the system successfully searches for mathematical deviations from the norm, which theoretically may correlate with a real zero-day attack.



