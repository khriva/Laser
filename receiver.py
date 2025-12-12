import numpy as np
import sounddevice as sd
import time
from scipy import signal
import warnings
warnings.filterwarnings('ignore')

class LaserMicrophone:
    def init(self, fs=44100, buffer_size=1024):
        self.fs = fs
        self.buffer_size = buffer_size
        self.running = False
        self.audio_stream = sd.OutputStream(
            samplerate=fs,
            channels=1,
            dtype='float32',
            blocksize=buffer_size
        )
        self.audio_stream.start()
        self._setup_filters()
    
    def _setup_filters(self):
        self.bp_b, self.bp_a = signal.butter(4, [100, 4000], 'bandpass', fs=self.fs)
        self.lp_b, self.lp_a = signal.butter(6, 3000, 'low', fs=self.fs)
        self.hp_b, self.hp_a = signal.butter(2, 80, 'high', fs=self.fs)
    
    def _simulate_photodiode_signal(self, duration):
        t = np.linspace(0, duration, int(self.fs * duration), False)
        
        voice_freq = 250 + 50 * np.sin(2 * np.pi * 2 * t)
        voice = 0.5 * np.sin(2 * np.pi * voice_freq * t)
        
        vibration = 0.3 * np.sin(2 * np.pi * 120 * t)
        
        window_vibration = 0.1 * np.sin(2 * np.pi * 15 * t)
        
        laser_carrier = 5000
        modulated = (1 + 0.8 * (voice + vibration + window_vibration)) * np.sin(2 * np.pi * laser_carrier * t)
        
        noise = 0.05 * np.random.randn(len(t))
        
        return modulated + noise, voice
    
    def am_demodulate(self, signal_data):
        analytic = signal.hilbert(signal_data)
        envelope = np.abs(analytic)
        
        envelope = signal.filtfilt(self.hp_b, self.hp_a, envelope)
        audio = signal.filtfilt(self.lp_b, self.lp_a, envelope)
        
        audio = signal.filtfilt(self.bp_b, self.bp_a, audio)
        
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
        
        return audio
    
    def start(self, duration=10):
        self.running = True
        print(f"Запуск лазерного микрофона на {duration} секунд...")
        
        raw_signal, original_voice = self._simulate_photodiode_signal(duration)
        
        audio = self.am_demodulate(raw_signal)
        
        chunks = np.array_split(audio, int(duration * self.fs / self.buffer_size))
        
        for chunk in chunks:
            if not self.running:
                break
            if len(chunk) > 0:
                self.audio_stream.write(chunk.astype(np.float32).reshape(-1, 1))
        
        print("Завершено.")
        
        return audio, original_voice, raw_signal
    
    def stop(self):
        self.running = False
        self.audio_stream.stop()

if name == "main":
    mic = LaserMicrophone(fs=22050, buffer_size=512)
    
    try:
        audio_output, original_voice, raw_signal = mic.start(duration=5)
        
        print(f"Сырой сигнал: {len(raw_signal)} отсчётов")
        print(f"Восстановленный звук: {len(audio_output)} отсчётов")
        
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(3, 1, figsize=(10, 8))
        
        t_audio = np.linspace(0, 5, len(audio_output))
        axes[0].plot(t_audio, audio_output)
        axes[0].set_title('Восстановленный звук')
        axes[0].set_xlabel('Время (с)')
        axes[0].set_ylabel('Амплитуда')
        axes[0].grid(True)
        
        t_original = np.linspace(0, 5, len(original_voice))
        axes[1].plot(t_original, original_voice)
        axes[1].set_title('Исходный голос (для сравнения)')
        axes[1].set_xlabel('Время (с)')
        axes[1].set_ylabel('Амплитуда')
        axes[1].grid(True)
        
        t_raw = np.linspace(0, 5, min(1000, len(raw_signal)))
        axes[2].plot(t_raw, raw_signal[:1000])
        axes[2].set_title('Сырой сигнал с фотодиода (первые 1000 отсчётов)')
        axes[2].set_xlabel('Время (с)')
        axes[2].set_ylabel('Амплитуда')
        axes[2].grid(True)
        
        plt.tight_layout()
        plt.show()
        
    except KeyboardInterrupt:
        print("\nПрервано пользователем")
    finally:
        mic.stop()
