# Welcome to the multi-modal-emotion-prediction wiki!

### This repository contains the code developed as a Google Summer of Code project,
in which we explored the problem of emotion recognition from dialogues. The approach we took was building a multi-modal machine learning model utilizing several modalities to make the best prediction.

Using an [IEMOCAP (The Interactive Emotional Dyadic Motion Capture)](http://sail.usc.edu/iemocap/index.html) data set comprising (among others) audio recordings and transcripts aligned word by word with the speech, we could split audio into short functional utterances. This allowed us for using a hierarchical Long Short-Term Memory (LSTM) model that firstly analyses an audio segment corresponding to one word, then combines information extracted from all of the words from the sentence and based on the collective knowledge makes a prediction about the emotional load of the whole sentence. We hoped that this approach could offer currently not available insights letting us understand better what is it exactly that makes a sequence of audio features evoke a particular emotional response. 
  
The report presents data preprocessing steps, the detailed architecture of the model and preliminary results of training. 

## DATA

TL;DR
You don't need to do all of the data preprocessing steps yourself in order to run the model, since the binary TensorFlow files are a part of the repository. If you would like to test the model with other data sets, you can do it by writing your data to binaries of the same structure as the ones used here. XXXXXX file will help you figuring out how to do it. Yet, it may be valuable to read this lengthy section in order to understand our motivation in constructing data files the way we did.

### IEMOCAP Data Set
The IEMOCAP data set consists of multi-modal data collected during over 12 hours of interactions between two actors. In our experiments we used only a part of available data: sentences separated from longer dialogues, corresponding transcripts and emotional evaluations. From those we discarded sentences for which there were no matching transcripts as well as these with an ambiguous or 'rare' emotional assignment. The emotions used for the training (happiness, sadness, excitation, frustration, anger and neutral) are marked yellow in the histogram.

[[images/Screenshot from 2017-08-29 01-24-11.png]]

### Audio preprocessing
We extracted short term features (zero crossing rate, energy, entropy of energy, spectral centroid, spectral spread, spectral entropy, spectral flux, spectral rolloff, MFCCs, chroma vector and chroma deviation - together 34 digits per frame) from *.wav files representing single sentences with pyAudioAnalysis library. For calculations we used a 20 ms window with a 10 ms overlap. This step can be done automatically over a big amount of files with the script data_preprocessing.sh (modified according to paths on your computer). 

### Alignment with transcript

[[images/transcripts.png]]

Since files with aligned transcripts included the timing in units corresponding to 10 ms, we were able to precisely extract features corresponding to single words from transcripts.  All frames containing no words and described as 'silence', 'breathing', 'laughter' etc., were excluded from the data. 

[[images/alignment.png]]

We excluded all the words that lasted more than 600 ms. This meant discarding some 2.6 % of spoken words and, since a typical speech speed is estimated to be 225 words per minute - meaning a mean duration of a word (excluding pauses) about 266 ms and a slow speech 100 words per minute - with one word lasting 600 ms, seemed to be a valid cut-off for getting rid of possibly misaligned words. Importantly, there was not a single word completely lost in the procedure - all of the rejected words had also 'shorter' realizations that were kept.
Similarly, we restricted the number of words in the sentence. Since the sentence length distribution had a long tail of outliers, we decided to keep sentences not longer than 25 words in order to decrease the computation time. This resulted in  using 88 % of the data for the further analysis.

While it is possible to use the sequence length as a parameter of the `tf.nn.bidirectional_dynamic_rnn` function used to initialize the network, it turned out that restricting the length of sequences was beneficial in terms of both computational efficiency and network's performance.

## MODEL

[[images/model.png]]

## RUNNING EXPERIMENTS / PRELIMINARY RESULTS

## DISCUSSION

## CONCLUSIONS



