import { Upload, Mic, FileAudio, ArrowRight } from "lucide-react";
import { useEffect, useRef } from "react";

export default function UploadCard({
  uploadedFile,
  isRecording,
  onFileUpload,
  onToggleRecording,
  canAnalyze,
  onAnalyze,
}) {
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);

  // DEFINED FIRST: To prevent "Cannot access before initialization" syntax/lint errors
  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mediaRecorder = new MediaRecorder(stream);
      
      mediaRecorderRef.current = mediaRecorder;
      audioChunksRef.current = [];

      mediaRecorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      mediaRecorder.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: mediaRecorder.mimeType });
        const audioFile = new File([audioBlob], "voice_recording.wav", { 
          type: "audio/wav", 
          lastModified: Date.now() 
        });
        
        onFileUpload(audioFile);

        stream.getTracks().forEach((track) => track.stop());
      };

      mediaRecorder.start();
    } catch (error) {
      console.error("Microphone access denied or not supported:", error);
      onToggleRecording();
      alert("Could not access the microphone. Please check your browser permissions.");
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      mediaRecorderRef.current.stop();
    }
  };

  // CALLED SECOND: useEffect now safely references the initialized functions
  useEffect(() => {
    if (isRecording) {
      startRecording();
    } else {
      stopRecording();
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [isRecording]);

  return (
    <section className="bg-white rounded-xl shadow-sm border border-slate-200 p-6">
      <h2 className="text-2xl font-semibold text-slate-800 mb-2">
        User Exploratory Mode
      </h2>
      <p className="text-slate-600 mb-6">
        Upload your own sustained vowel{" "}
        <span className="font-medium">"aaa"</span> phonation or record directly
        to receive predictions from the best-performing models.
      </p>

      <div className="grid md:grid-cols-2 gap-4">
        <label className="flex flex-col items-center justify-center h-40 border-2 border-dashed border-slate-300 rounded-lg cursor-pointer hover:border-blue-400 hover:bg-blue-50/50 transition-all">
          <div className="flex flex-col items-center justify-center">
            {uploadedFile ? (
              <>
                <FileAudio className="w-10 h-10 text-blue-600 mb-2" />
                <p className="text-sm font-medium text-slate-700">
                  {uploadedFile.name}
                </p>
                <p className="text-xs text-slate-500 mt-1">Click to change</p>
              </>
            ) : (
              <>
                <Upload className="w-10 h-10 text-slate-400 mb-2" />
                <p className="text-sm font-medium text-slate-700">
                  Upload WAV File
                </p>
                <p className="text-xs text-slate-500 mt-1">
                  Your audio recording
                </p>
              </>
            )}
          </div>

          <input
            type="file"
            className="hidden"
            accept=".wav"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onFileUpload(file);
            }}
          />
        </label>

        <button
          onClick={onToggleRecording}
          className={[
            "flex flex-col items-center justify-center h-40 border-2 border-dashed rounded-lg transition-all",
            isRecording
              ? "border-red-400 bg-red-50"
              : "border-slate-300 hover:border-teal-400 hover:bg-teal-50/50",
          ].join(" ")}
        >
          <Mic
            className={[
              "w-10 h-10 mb-2",
              isRecording ? "text-red-600 animate-pulse" : "text-slate-400",
            ].join(" ")}
          />
          <p className="text-sm font-medium text-slate-700">
            {isRecording ? "Recording..." : "Record Audio"}
          </p>
          <p className="text-xs text-slate-500 mt-1">
            {isRecording ? "Click to stop" : "Direct microphone input"}
          </p>
        </button>
      </div>

      {canAnalyze && (
        <div className="mt-6 flex justify-center">
          <button
            onClick={onAnalyze}
            className="flex items-center gap-2 px-6 py-3 bg-blue-600 text-white font-semibold rounded-lg hover:bg-blue-700 transition-all shadow-md hover:shadow-lg"
          >
            Analyze Sample
            <ArrowRight className="w-4 h-4" />
          </button>
        </div>
      )}
    </section>
  );
}