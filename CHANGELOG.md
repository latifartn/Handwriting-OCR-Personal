\# Changelog



This file documents notable changes and improvements to the OCR system.



**2026-11-02 – OCR Pipeline Improvements**



**Image Preparation**

\- Added PDF page rendering and image preparation for VLM processing.

\- Added page cleaning through `clean\_page()` while preserving handwritten content.

\- Added PNG encoding through `encode\_png()`, using lossless compression to avoid additional image-quality degradation during encoding.

\- Added conditional image resizing when pages exceed the configured maximum dimensions.



**Phase 1 – Handwriting Transcription**

\- Improved the handwriting transcription workflow using a Vision-Language Model (VLM).

\- Processes prepared page images and generates textual transcriptions of handwritten content.

\- Focuses on capturing the original document content as accurately and literally as possible.



**Phase 2 – Layout-Aware Information** Extraction

\- Introduced an additional VLM analysis of each document page.

\- Added layout-aware identification of labels and their corresponding values.

\- Uses visual positioning and contextual information to establish label–value relationships.

\- Integrates extracted information into the existing transcription.



**Output Improvements**

\- More complete transcriptions with additional extracted information.

\- Better organization and readability.

\- Clearer relationships between document labels and values.

\- More useful structured output for subsequent document digitization and data processing.



**Performance**

\- Processing time increased approximately 2–3 times compared to the previous version due to the additional VLM analysis.

\- This introduces a trade-off between processing speed and the amount of information extracted.

