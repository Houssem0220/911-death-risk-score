911 recordings - automatic transcripts / transcriptions automatiques
=======================================================================

EN
- transcripts.csv: one row per transcribed recording (file_name, text).
- calls/<call>.txt: the same text, one file per recording.
- Raw automatic transcription (English): plain text, no speaker labels, no timestamps.
  It may contain errors.

How the transcripts were made
- Library: faster-whisper 1.2.1 (CTranslate2 4.7.1), model large-v3
  (Hugging Face: Systran/faster-whisper-large-v3), float16 on an NVIDIA GPU.
- Input: each mp3 as provided by Kaggle, decoded by faster-whisper to 16 kHz mono. If that
  decoder fails on a file, the file is decoded with the ffmpeg command-line tool instead
  (same 16 kHz mono output).
- Call: model.transcribe(path, language="en", vad_filter=False, condition_on_previous_text=False)
- All other parameters are the library defaults: beam_size=5, best_of=5, patience=1,
  temperature fallback 0.0 -> 1.0 by steps of 0.2, compression_ratio_threshold=2.4,
  log_prob_threshold=-1.0, no_speech_threshold=0.6.
- The text of the segments returned by Whisper is joined with spaces.
- No voice activity detection: silence, noise or music may produce spurious text.

FR
- transcripts.csv : une ligne par enregistrement transcrit (file_name, text).
- calls/<call>.txt : le même texte, un fichier par enregistrement.
- Transcription automatique brute (anglais) : texte seul, sans locuteurs ni horodatage.
  Elle peut contenir des erreurs.

Comment les transcriptions ont été produites
- Librairie : faster-whisper 1.2.1 (CTranslate2 4.7.1), modèle large-v3
  (Hugging Face : Systran/faster-whisper-large-v3), en float16 sur GPU NVIDIA.
- Entrée : chaque mp3 tel que fourni par Kaggle, décodé par faster-whisper en 16 kHz mono. Si ce
  décodeur échoue sur un fichier, celui-ci est décodé avec l'outil ffmpeg en ligne de commande
  (même sortie 16 kHz mono).
- Appel : model.transcribe(path, language="en", vad_filter=False, condition_on_previous_text=False)
- Tous les autres paramètres sont ceux par défaut de la librairie : beam_size=5, best_of=5,
  patience=1, repli en température de 0.0 à 1.0 par pas de 0.2,
  compression_ratio_threshold=2.4, log_prob_threshold=-1.0, no_speech_threshold=0.6.
- Le texte des segments renvoyés par Whisper est concaténé avec des espaces.
- Pas de détection d'activité vocale : silences, bruit ou musique peuvent produire du texte parasite.
