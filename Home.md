# Welcome to the multi-modal-emotion-prediction wiki!

### This repository contains the code developed as a Google Summer of Code project,
in which we explored the problem of emotion recognition from dialogues. The approach we took was building a multi-modal machine learning model utilizing several modalities to make the best prediction.

Using an [IEMOCAP (The Interactive Emotional Dyadic Motion Capture)](http://sail.usc.edu/iemocap/index.html) data set comprising (among others) audio recordings and transcripts aligned word by word with the speech, we could split audio into short functional utterances. This allowed us for using a hierarchical Long Short-Term Memory (LSTM) model that firstly analyses an audio segment corresponding to one word, then combines information extracted from all of the words from the sentence and based on the collective knowledge makes a prediction about the emotional load of the whole sentence. We hoped that this approach could offer currently not available insights presenting how a sequence of given audio features results in a given emotional response. 
  
The report presents data preprocessing steps, the detailed architecture of the model and preliminary results of training. 