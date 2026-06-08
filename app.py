import streamlit as st
import os
import pickle
import numpy as np
from music21 import converter, instrument, note, chord, stream
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Activation

st.set_page_config(page_title="AI Music Composer", layout="centered")
st.title("🎵 AI Music Generation Dashboard")
st.write("Train a custom recurrent neural network (LSTM) and generate original MIDI musical arrangements completely in the cloud.")

# Initialize storage paths
os.makedirs("midi_data", exist_ok=True)
os.makedirs("data", exist_ok=True)

tab1, tab2 = st.tabs(["🏋️ Dataset & Training", "🎹 Compose Music"])

with tab1:
    st.header("1. Upload Training Data")
    uploaded_files = st.file_uploader(
        "Upload Classical or Jazz MIDI files (.mid or .midi)", 
        type=["mid", "midi"], 
        accept_multiple_files=True
    )
    
    if uploaded_files:
        st.success(f"{len(uploaded_files)} files loaded.")
        if st.button("Process Dataset"):
            with st.spinner("Extracting notes via music21..."):
                notes = []
                for uploaded_file in uploaded_files:
                    temp_path = os.path.join("midi_data", uploaded_file.name)
                    with open(temp_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    try:
                        midi = converter.parse(temp_path)
                        try: 
                            s2 = instrument.partitionByInstrument(midi)
                            notes_to_parse = s2.parts[0].recurse() 
                        except:
                            notes_to_parse = midi.flat.notes
                        for element in notes_to_parse:
                            if isinstance(element, note.Note):
                                notes.append(str(element.pitch))
                            elif isinstance(element, chord.Chord):
                                notes.append('.'.join(str(n) for n in element.normalOrder))
                    except Exception as e:
                        st.error(f"Error: {e}")
                    finally:
                        if os.path.exists(temp_path):
                            os.remove(temp_path)
                
                if notes:
                    with open("data/notes.pkl", "wb") as filepath:
                        pickle.dump(notes, filepath)
                    pitchnames = sorted(list(set(notes)))
                    n_vocab = len(pitchnames)
                    note_to_int = dict((n, idx) for idx, n in enumerate(pitchnames))
                    
                    X_input, y_output = [], []
                    for i in range(0, len(notes) - 100, 1):
                        X_input.append([note_to_int[n] for n in notes[i:i + 100]])
                        y_output.append(note_to_int[notes[i + 100]])
                        
                    X = np.reshape(X_input, (len(X_input), 100, 1)) / float(n_vocab)
                    from tensorflow.keras.utils import to_categorical
                    y = to_categorical(y_output, num_classes=n_vocab)
                    
                    np.save("data/X.npy", X)
                    np.save("data/y.npy", y)
                    st.success("Processing complete! Data matrices structured.")
                else:
                    st.error("No notes extracted.")

    st.markdown("---")
    st.header("2. Train AI Model")
    epochs = st.slider("Epochs", min_value=5, max_value=50, value=10, step=5)
    
    if st.button("Start Training Loops"):
        if not (os.path.exists("data/X.npy") and os.path.exists("data/y.npy")):
            st.error("Please process a dataset above first.")
        else:
            X = np.load("data/X.npy")
            y = np.load("data/y.npy")
            vocab_size = y.shape[1]
            
            model = Sequential()
            model.add(LSTM(128, input_shape=(X.shape[1], X.shape[2]), return_sequences=True))
            model.add(Dropout(0.3))
            model.add(LSTM(128, return_sequences=False))
            model.add(Dropout(0.3))
            model.add(Dense(vocab_size))
            model.add(Activation('softmax'))
            model.compile(loss='categorical_crossentropy', optimizer='adam')
            
            with st.spinner("Training weights layers on Streamlit resources..."):
                model.fit(X, y, epochs=epochs, batch_size=64, verbose=0)
                model.save("music_model.h5")
            st.success("Model trained successfully and cached locally!")

with tab2:
    st.header("Compose New Music")
    note_count = st.slider("Notes to generate", min_value=50, max_value=300, value=150, step=50)
    
    if st.button("Generate Music Track"):
        if not os.path.exists("music_model.h5") or not os.path.exists("data/notes.pkl"):
            st.error("Please process data and train the model in Tab 1 first.")
        else:
            with st.spinner("Predicting note distributions..."):
                with open("data/notes.pkl", "rb") as filepath:
                    notes = pickle.load(filepath)
                pitchnames = sorted(list(set(notes)))
                n_vocab = len(pitchnames)
                note_to_int = dict((n, i) for i, n in enumerate(pitchnames))
                int_to_note = dict((i, n) for i, n in enumerate(pitchnames))
                
                network_input = []
                for i in range(0, len(notes) - 100, 1):
                    network_input.append([note_to_int[char] for char in notes[i:i + 100]])
                
                model = Sequential()
                model.add(LSTM(128, input_shape=(100, 1), return_sequences=True))
                model.add(Dropout(0.3))
                model.add(LSTM(128, return_sequences=False))
                model.add(Dropout(0.3))
                model.add(Dense(n_vocab))
                model.add(Activation('softmax'))
                model.load_weights("music_model.h5")
                
                start = np.random.randint(0, len(network_input)-1)
                pattern = network_input[start]
                prediction_output = []
                
                for note_index in range(note_count):
                    prediction_input = np.reshape(pattern, (1, len(pattern), 1)) / float(n_vocab)
                    prediction = model.predict(prediction_input, verbose=0)
                    index = np.argmax(prediction)
                    prediction_output.append(int_to_note[index])
                    pattern.append(index)
                    pattern = pattern[1:]
                
                offset = 0
                output_notes = []
                for pat in prediction_output:
                    if ('.' in pat) or pat.isdigit():
                        notes_in_chord = pat.split('.')
                        chord_notes = [note.Note(int(c)) for c in notes_in_chord]
                        new_chord = chord.Chord(chord_notes)
                        new_chord.offset = offset
                        output_notes.append(new_chord)
                    else:
                        new_note = note.Note(pat)
                        new_note.offset = offset
                        output_notes.append(new_note)
                    offset += 0.5
                
                midi_stream = stream.Stream(output_notes)
                midi_stream.write('midi', fp='output.mid')
                
            st.success("Track generated successfully!")
            with open("output.mid", "rb") as file:
                st.download_button(
                    label="📥 Download Output MIDI File",
                    data=file,
                    file_name="ai_composition.mid",
                    mime="audio/midi"
                )
