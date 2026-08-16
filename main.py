import customtkinter as ctk
import numpy as np
import threading
import pyaudio
import time
import wave

from faster_whisper import WhisperModel
from transformers import pipeline
from funasr import AutoModel

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# UI colors
COLOR_PRIMARY = "#3B82F6"
COLOR_PRIMARY_HOVER = "#2563EB"
COLOR_DANGER = "#EF4444"
COLOR_DANGER_HOVER = "#B91C1C"
COLOR_SUCCESS = "#10B981"
COLOR_SUCCESS_HOVER = "#059669"
COLOR_DISABLED = "#4B5563"
COLOR_CARD = "#1F2430"
COLOR_TEXT_MUTED = "#9CA3AF"

FONT_TITLE = ("Arial", 30, "bold")
FONT_SUBTITLE = ("Arial", 16)
FONT_QUESTION = ("Arial", 26, "bold")
FONT_BUTTON = ("Arial", 15, "bold")
FONT_LABEL = ("Arial", 15)
FONT_SMALL = ("Arial", 13)
FONT_SCORE = ("Arial", 40, "bold")

# report screen colors
EMOTION_COLORS = {
    'joy': "#FBBF24",
    'happy': "#FBBF24",

    'neutral': "#9CA3AF",

    'sadness': "#60A5FA",
    'sad': "#60A5FA",

    'surprise': "#34D399",
    'surprised': "#34D399",

    'disgust': "#A78BFA",
    'disgusted': "#A78BFA",

    'anger': "#F87171",
    'angry': "#F87171",

    'fear': "#F472B6",
    'fearful': "#F472B6",
}


class StressEval(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Stress Eval")
        self.configure(fg_color="#111318")
        self.after(10, self.maximize)

        self.recording = False
        self.audio_frames = []
        self.stream = None

        self.p = pyaudio.PyAudio()

        self.text_analysis = {
            'joy': 0,
            'neutral': 0,
            'sadness': 0,
            'surprise': 0,
            'disgust': 0,
            'anger': 0,
            'fear': 0,
        }

        self.voice_analysis = {
            'happy': 0,
            'disgusted': 0,
            'fearful': 0,
            'neutral': 0,
            'sad': 0,
            'angry': 0,
            'surprised': 0,
        }

        self.question_list = [
            '1. How are you feeling today?',
            '2. How has your day been?',
            '3. How have you been sleeping recently?',
            # '4. How much energy have you had today?',
            # '5. Is there anything that has been bothering you recently?',
            # '6. How difficult has your work felt recently?',
            # '7. Have you been able to relax recently?',
            # '8. How are things with the people around you?',
            # '9. Do you feel overwhelmed by anything right now?',
            # '10. What has been the best part of your day?',
        ]
        self.question_list_hi = [
            '1. आज आप कैसा महसूस कर रहे हैं?',
            '2. आपका दिन कैसा रहा?',
            '3. आजकल आपकी नींद कैसी है?',
            # '4. आज आपके पास कितनी एनर्जी थी?',
            # '5. क्या हाल-फिलहाल में कोई ऐसी बात है जो आपको परेशान कर रही है?',
            # '6. हाल-फिलहाल में आपका काम कितना मुश्किल लगा है?',
            # '7. क्या आप हाल-फिलहाल में आराम कर पाए हैं?',
            # '8. आपके आस-पास के लोगों के साथ सब कैसा चल रहा है?',
            # '9. क्या अभी आपको किसी चीज़ का बहुत ज़्यादा दबाव महसूस हो रहा है?',
            # '10. आपके दिन का सबसे अच्छा हिस्सा क्या रहा है?',

        ]
        self.question_counter = 0

        self.container = ctk.CTkFrame(self, fg_color="transparent")
        self.container.place(relx=0.5, rely=0.5, anchor="center")

        self.status = ctk.CTkLabel(self.container, text='LOADING', font=FONT_TITLE)
        self.status.pack(pady=(0, 10))

        self.spinner = ctk.CTkLabel(self.container, text="⏳", font=("Arial", 40))
        self.spinner.pack()

        self.animation_frames = ["⏳", "🔄", "⚡", "✨"]
        self.frame_index = 0

        threading.Thread(target=self.load_models, daemon=True).start()
        self.animate_spinner()

    def maximize(self):
        self.state("zoomed")

    def _clear_container(self):
        for widget in self.container.winfo_children():
            widget.destroy()

    def animate_spinner(self):
        self.frame_index = (self.frame_index + 1) % len(self.animation_frames)
        self.spinner.configure(text=self.animation_frames[self.frame_index])

        if self.status.cget('text') == 'LOADING':
            self.after(200, self.animate_spinner)

        else:
            self.questions()

    # ================================ loading model ==================================
    def load_models(self):

        self.voice_emotion_model = AutoModel(
            model="iic/emotion2vec_plus_base"
        )

        self.text_emotion_model = pipeline(
            "text-classification",
            model="j-hartmann/emotion-english-distilroberta-base",
            top_k=None,
            local_files_only=True,
        )

        self.audio_to_text_model = WhisperModel("base")

        # self.status.configure(text = 'Done')
        self.after(0, lambda: self.status.configure(text='Done'))

    # =============================== analysing ==================================
    def extract_text(self):
        audio_data = b"".join(self.audio_frames)

        audio_array = np.frombuffer(
            audio_data,
            dtype=np.int16
        )

        self.audio_array = audio_array.astype(np.float32) / 32768.0

        segments, info = self.audio_to_text_model.transcribe(self.audio_array)

        self.extracted_text = ''
        for segment in segments:
            self.extracted_text += segment.text

        self.extracted_text_label.configure(text=self.extracted_text)

    def sentiment_and_vocie_analysis(self):
        # text analysis
        text = self.question_list[self.question_counter] + self.extracted_text

        extracted_emotions_from_text = self.text_emotion_model(text)

        print(extracted_emotions_from_text)

        for i in extracted_emotions_from_text[0]:
            label, score = i.items()

            self.text_analysis[label[1]] += score[1]

        # voice analysis
        extracted_emotions_from_voice = self.voice_emotion_model.generate(
            input=self.audio_array,
            granularity="utterance",
            extract_embedding=False
        )

        labels = []
        scores = []
        for key, value in extracted_emotions_from_voice[0].items():
            if key == 'labels':
                labels = value

            if key == 'scores':
                scores = value

        for i, j in zip(labels, scores):

            i = i.split('/')[-1]
            if i in self.voice_analysis:
                self.voice_analysis[i] += j

            print(f'{i} -> {j}')

        print(self.text_analysis)
        print(self.voice_analysis)

    # ========================== UI Helper =====================================
    def _build_bar_chart(self, parent, title, data):
        section = ctk.CTkFrame(parent, fg_color=COLOR_CARD, corner_radius=16)
        section.pack(fill='x', pady=12, padx=10)

        header = ctk.CTkLabel(section, text=title, font=("Arial", 18, "bold"))
        header.pack(anchor='w', padx=20, pady=(16, 8))

        for key, value in data.items():
            row = ctk.CTkFrame(section, fg_color="transparent")
            row.pack(fill='x', padx=20, pady=4)

            name_label = ctk.CTkLabel(row, text=key.capitalize(), font=FONT_LABEL,
                                       width=100, anchor='w')
            name_label.pack(side='left')

            bar = ctk.CTkProgressBar(
                row, width=320, height=18, corner_radius=9,
                progress_color=EMOTION_COLORS.get(key, COLOR_PRIMARY),
            )
            bar.pack(side='left', padx=12)
            clamped = min(max(value, 0.0), 1.0)
            bar.set(clamped)

            value_label = ctk.CTkLabel(row, text=f'{value:.2f}', font=FONT_SMALL,
                                        width=45, text_color=COLOR_TEXT_MUTED)
            value_label.pack(side='left')

        ctk.CTkLabel(section, text="", font=("Arial", 2)).pack(pady=(0, 6))

    def get_report(self):
        for k, v in self.text_analysis.items():
            self.text_analysis[k] = v / len(self.question_list)

        for k, v in self.voice_analysis.items():
            self.voice_analysis[k] = v / len(self.question_list)

        text_stress = self.text_analysis['sadness'] + self.text_analysis['disgust'] + \
            self.text_analysis['anger'] + self.text_analysis['fear']
        voice_stress = self.voice_analysis['angry'] + self.voice_analysis['sad'] + \
            self.voice_analysis['fearful'] + self.voice_analysis['disgusted']

        stress_score = (text_stress * 0.3) + (voice_stress * 0.7)

        self._clear_container()

        # dynamic color
        if stress_score < 0.33:
            score_color = COLOR_SUCCESS
        elif stress_score < 0.66:
            score_color = "#FBBF24"
        else:
            score_color = COLOR_DANGER

        title_label = ctk.CTkLabel(self.container, text="Your Stress Report",
                                    font=FONT_TITLE)
        title_label.pack(pady=(0, 20))

        score_card = ctk.CTkFrame(self.container, fg_color=COLOR_CARD, corner_radius=18)
        score_card.pack(fill='x', pady=(0, 10), padx=10)

        ctk.CTkLabel(score_card, text="Overall Stress Score", font=FONT_SUBTITLE,
                     text_color=COLOR_TEXT_MUTED).pack(pady=(18, 4))
        self.stress_score_label = ctk.CTkLabel(
            score_card, text=f'{stress_score:.2f}', font=FONT_SCORE, text_color=score_color
        )
        self.stress_score_label.pack(pady=(0, 18))

        self.text_analysis_label = self._build_bar_chart(
            self.container, "Text Emotion Analysis", self.text_analysis
        )
        self.voice_analysis_label = self._build_bar_chart(
            self.container, "Voice Emotion Analysis", self.voice_analysis
        )

    # ========================== Audio ============================
    def play_recording(self):

        if not self.audio_frames:
            return

        threading.Thread(
            target=self._play_recording,
            daemon=True
        ).start()

    def _play_recording(self):

        stream = self.p.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=16000,
            output=True
        )

        for data in self.audio_frames:
            stream.write(data)

        stream.stop_stream()
        stream.close()

    def toggle_recording(self):

        if self.recording == False:

            # Start recording
            self.recording = True
            self.audio_frames = []

            self.record_btn.configure(
                text="Stop Recording",
                fg_color=COLOR_DANGER,
                hover_color=COLOR_DANGER_HOVER
            )

            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=16000,
                input=True,
                frames_per_buffer=1024
            )

            self.record_audio()

        else:

            # Stop recording
            self.recording = False

            self.record_btn.configure(
                text="Re-Record",
                fg_color=COLOR_PRIMARY,
                hover_color=COLOR_PRIMARY_HOVER,
            )

            self.stream.stop_stream()
            self.stream.close()

            self.play_btn.configure(state='normal')
            self.next_question_btn.configure(state='normal')

            self.extract_text()

    def record_audio(self):

        if self.recording:

            data = self.stream.read(
                1024,
                exception_on_overflow=False
            )
            self.audio_frames.append(data)

            # Run this function again
            app.after(10, self.record_audio)

    def next_question(self):

        self.record_btn.configure(state='disabled')
        self.next_question_btn.configure(state='disabled')
        self.play_btn.configure(state='disabled')
        self.update_idletasks()

        self.sentiment_and_vocie_analysis()

        self.question_counter += 1

        if self.question_counter == len(self.question_list):
            self._clear_container()
            self.get_report()
        else:
            self._clear_container()
            self.questions()

    # ============================ questions ===============================
    def questions(self):

        self._clear_container()

        card = ctk.CTkFrame(self.container, fg_color=COLOR_CARD, corner_radius=20)
        card.pack(padx=10, pady=10)

        self.question_box = ctk.CTkLabel(
            card, text=self.question_list[self.question_counter],
            font=FONT_QUESTION, wraplength=700, justify="center"
        )
        self.question_box.pack(padx=40, pady=(36, 4))

        self.question_box_hi = ctk.CTkLabel(
            card, text=self.question_list_hi[self.question_counter],
            font=FONT_SUBTITLE, text_color=COLOR_TEXT_MUTED,
            wraplength=700, justify="center"
        )
        self.question_box_hi.pack(padx=40, pady=(0, 24))

        self.extracted_text_label = ctk.CTkLabel(
            card, text='Extracted text appears here', font=FONT_LABEL,
            text_color=COLOR_TEXT_MUTED, wraplength=650, justify="center"
        )
        self.extracted_text_label.pack(padx=40, pady=(0, 24))

        button_row = ctk.CTkFrame(card, fg_color="transparent")
        button_row.pack(padx=40, pady=(0, 36))

        self.record_btn = ctk.CTkButton(
            button_row, text='Start Recording', command=self.toggle_recording,
            font=FONT_BUTTON, fg_color=COLOR_PRIMARY, hover_color=COLOR_PRIMARY_HOVER,
            width=170, height=42, corner_radius=10,
        )
        self.record_btn.pack(side='left', padx=8)

        self.play_btn = ctk.CTkButton(
            button_row, text="Play Recording", command=self.play_recording,
            state="disabled", font=FONT_BUTTON, fg_color=COLOR_SUCCESS,
            hover_color=COLOR_SUCCESS_HOVER, width=170, height=42, corner_radius=10,
        )
        self.play_btn.pack(side='left', padx=8)

        self.next_question_btn = ctk.CTkButton(
            button_row, text='Next Question', command=self.next_question,
            state="disabled", font=FONT_BUTTON, fg_color=COLOR_PRIMARY,
            hover_color=COLOR_PRIMARY_HOVER, width=170, height=42, corner_radius=10,
        )
        self.next_question_btn.pack(side='left', padx=8)


app = StressEval()
app.mainloop()