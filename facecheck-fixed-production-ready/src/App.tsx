import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as faceapi from '@vladmandic/face-api';
import { 
  Camera, 
  Activity, 
  Users, 
  ShieldCheck, 
  ArrowRightLeft, 
  TrendingUp, 
  TrendingDown, 
  Minus,
  RefreshCw,
  LayoutDashboard,
  Store,
  Info
} from 'lucide-react';
import { 
  BarChart, 
  Bar, 
  XAxis, 
  YAxis, 
  CartesianGrid, 
  Tooltip, 
  ResponsiveContainer, 
  PieChart, 
  Pie, 
  Cell 
} from 'recharts';
import { motion, AnimatePresence } from 'motion/react';
import { cn, formatTimestamp } from './lib/utils';

// Sabitler
const MODEL_URL = 'https://cdn.jsdelivr.net/npm/@vladmandic/face-api/model/';
const COLORS = ['#6366f1', '#10b981', '#f59e0b']; // Çivit, Zümrüt, Kehribar
const SIMILARITY_THRESHOLD = 0.75; // Cosine similarity eşiği (yüz eşleştirme)
const RETENTION_TIME = 2 * 60 * 60 * 1000; // 2 saat (milisaniye)
const SCAN_INTERVAL = 2000; // 2 saniyede bir tarama

// Tipler
type AppMode = 'terminal' | 'dashboard';

interface FaceRecord {
  embedding: number[];
  entryTime: number;
  entrySentiment: string;
  exitTime?: number;
  exitSentiment?: string;
  status: 'entered' | 'exited';
  id: string;
}

interface Stats {
  totalVisits: number;
  currentOccupancy: number;
  sentimentDistribution: {
    improved: number;
    declined: number;
    neutral: number;
  };
  recentActivity: any[];
}

export default function App() {
  const [appMode, setAppMode] = useState<AppMode>('terminal');
  const [isModelLoaded, setIsModelLoaded] = useState(false);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [stats, setStats] = useState<Stats | null>(null);
  const [lastResult, setLastResult] = useState<any>(null);
  const [capturedImage, setCapturedImage] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastAction, setLastAction] = useState<'entry' | 'exit' | null>(null);
  const [actionMessage, setActionMessage] = useState<string>('');
  const [actionColor, setActionColor] = useState<'purple' | 'gray'>('purple');
  const [happinessScore, setHappinessScore] = useState<number>(0);

  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const faceStoreRef = useRef<Map<string, FaceRecord>>(new Map());
  const resultTimeoutRef = useRef<NodeJS.Timeout | null>(null);
  
  // Modelleri yükle
  useEffect(() => {
    const loadModels = async () => {
      try {
        await Promise.all([
          faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URL),
          faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URL),
          faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URL),
          faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URL),
        ]);
        setIsModelLoaded(true);
      } catch (err) {
        console.error('Failed to load models:', err);
        setError('AI modelleri yüklenemedi. İnternet bağlantınızı kontrol edin.');
      }
    };
    loadModels();
    
    // Cleanup: Bileşen unmount olduğunda timeout'ları temizle
    return () => {
      if (resultTimeoutRef.current) {
        clearTimeout(resultTimeoutRef.current);
      }
    };
  }, []);

  // Cosine Similarity hesapla
  const cosineSimilarity = (vec1: number[], vec2: number[]): number => {
    const dotProduct = vec1.reduce((sum, val, i) => sum + val * vec2[i], 0);
    const magnitude1 = Math.sqrt(vec1.reduce((sum, val) => sum + val * val, 0));
    const magnitude2 = Math.sqrt(vec2.reduce((sum, val) => sum + val * val, 0));
    return dotProduct / (magnitude1 * magnitude2);
  };

  // Bellekteki yüzlerle eşleştir
  const findMatchingFace = (embedding: number[]): FaceRecord | null => {
    let bestMatch: FaceRecord | null = null;
    let highestSimilarity = SIMILARITY_THRESHOLD;

    for (const record of faceStoreRef.current.values()) {
      const similarity = cosineSimilarity(embedding, record.embedding);
      if (similarity > highestSimilarity) {
        highestSimilarity = similarity;
        bestMatch = record;
      }
    }

    return bestMatch;
  };

  // Bellek temizliği (2 saati aşmış kayıtları sil)
  const cleanupExpiredRecords = () => {
    const now = Date.now();
    const idsToDelete: string[] = [];

    for (const [id, record] of faceStoreRef.current.entries()) {
      const age = now - record.entryTime;
      if (age > RETENTION_TIME) {
        idsToDelete.push(id);
      }
    }

    idsToDelete.forEach(id => faceStoreRef.current.delete(id));
  };

  // İstatistikleri al
  const fetchStats = async () => {
    setError(null);
    try {
      const res = await fetch('/api/dashboard-stats');
      const data = await res.json();
      setStats(data);
    } catch (err) {
      console.error('Failed to fetch stats:', err);
    }
  };

  useEffect(() => {
    if (appMode === 'dashboard') {
      fetchStats();
      const interval = setInterval(fetchStats, 5000);
      return () => clearInterval(interval);
    }
  }, [appMode]);

  // Kamerayı başlat/durdur
  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'user', width: { ideal: 1280 }, height: { ideal: 720 } },
        audio: false
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err) {
      console.error('Camera error:', err);
      setError('Kameraya erişilemedi.');
    }
  };

  const stopCamera = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      const stream = videoRef.current.srcObject as MediaStream;
      stream.getTracks().forEach(track => track.stop());
    }
  };

  useEffect(() => {
    if (appMode === 'terminal' && isModelLoaded) {
      startCamera();
      
      // Sürekli yüz taraması için döngü başlat
      const scanInterval = setInterval(() => {
        analyzeMood();
      }, SCAN_INTERVAL);
      
      // Bellek temizliği için periyodik döngü (her 5 dakikada bir)
      const cleanupInterval = setInterval(() => {
        cleanupExpiredRecords();
      }, 5 * 60 * 1000);
      
      return () => {
        clearInterval(scanInterval);
        clearInterval(cleanupInterval);
        stopCamera();
      };
    }
  }, [appMode, isModelLoaded]);

  // Yüz analizi döngüsü (Face Re-ID mantığı)
  const analyzeMood = async () => {
    if (!videoRef.current || isProcessing) return;

    setIsProcessing(true);
    setIsAnalyzing(true);
    setLastResult(null);
    setCapturedImage(null);

    let detectionTarget: HTMLVideoElement | HTMLCanvasElement | null = videoRef.current;

    if (canvasRef.current && videoRef.current?.videoWidth && videoRef.current?.videoHeight) {
      const canvas = canvasRef.current;
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
        setCapturedImage(canvas.toDataURL('image/jpeg', 0.9));
        detectionTarget = canvas;
      }
    }

    const detections = await faceapi
      .detectSingleFace(detectionTarget, new faceapi.TinyFaceDetectorOptions())
      .withFaceLandmarks()
      .withFaceExpressions()
      .withFaceDescriptor();

    if (detections) {
      const embedding = Array.from(detections.descriptor);
      const expressions = detections.expressions;
      
      // Mutluluk skorunu hesapla (happiness level)
      const happiness = (expressions as any).happy || 0;
      setHappinessScore(Math.round(happiness * 100));
      
      const primarySentiment = Object.keys(expressions).reduce((a, b) => 
        (expressions as any)[a] > (expressions as any)[b] ? a : b
      );

      // Bellek temizliği (eski kayıtları sil)
      cleanupExpiredRecords();

      // Bellekteki yüzlerle eşleştir
      const matchingFace = findMatchingFace(embedding);
      let isEntry = true;
      let message = 'Hoş Geldiniz! 👋';
      let color: 'purple' | 'gray' = 'purple';
      let endpoint = '/api/process-entry';

      if (matchingFace && matchingFace.status === 'entered') {
        // Çıkış işlemi
        isEntry = false;
        message = 'Güle Güle! 👋';
        color = 'gray';
        endpoint = '/api/process-exit';
        matchingFace.exitTime = Date.now();
        matchingFace.exitSentiment = primarySentiment;
        matchingFace.status = 'exited';
        // Çıkış sonrası embedding'i bellekten sil
        faceStoreRef.current.delete(matchingFace.id);
      } else if (!matchingFace) {
        // Yeni yüz: Giriş işlemi
        const newRecord: FaceRecord = {
          embedding,
          entryTime: Date.now(),
          entrySentiment: primarySentiment,
          status: 'entered',
          id: `face_${Date.now()}_${Math.random().toString(36).substr(2, 9)}`
        };
        faceStoreRef.current.set(newRecord.id, newRecord);
      }

      // UI geri bildirimini güncelle
      setLastAction(isEntry ? 'entry' : 'exit');
      setActionMessage(message);
      setActionColor(color);

      // Mutluluk skorunu ve duygu verilerini sunucuya gönder
      try {
        const response = await fetch(endpoint, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ 
            embedding, 
            sentiment: primarySentiment,
            action: isEntry ? 'entry' : 'exit',
            message,
            happinessScore: happiness,
            happiness: Math.round(happiness * 100)
          })
        });
        
        const result = await response.json();
        if (result.success) {
          setLastResult(result);
          fetchStats(); // İstatistikleri güncelle
          
          // Sonuç gösterildikten sonra 3 saniye sonra tarama moduna dön
          if (resultTimeoutRef.current) {
            clearTimeout(resultTimeoutRef.current);
          }
          resultTimeoutRef.current = setTimeout(() => {
            setLastResult(null);
            setLastAction(null);
            setActionMessage('');
            setIsAnalyzing(false);
          }, 3000);
        } else {
          setLastResult({ error: result.error });
          // Hata durumunda da 3 saniye sonra temizle
          if (resultTimeoutRef.current) {
            clearTimeout(resultTimeoutRef.current);
          }
          resultTimeoutRef.current = setTimeout(() => {
            setLastResult(null);
            setLastAction(null);
            setActionMessage('');
            setIsAnalyzing(false);
          }, 3000);
        }
      } catch (err) {
        console.error(err);
        setLastResult({ error: 'Sunucu hatası' });
        // Hata durumunda da 3 saniye sonra temizle
        if (resultTimeoutRef.current) {
          clearTimeout(resultTimeoutRef.current);
        }
        resultTimeoutRef.current = setTimeout(() => {
          setLastResult(null);
          setLastAction(null);
          setActionMessage('');
          setIsAnalyzing(false);
        }, 3000);
      }
    } else {
      // Yüz tespit edilemedi
      setIsAnalyzing(false);
      if (lastResult?.error !== 'Yüz tespit edilemedi') {
        setLastResult({ error: 'Yüz tespit edilemedi' });
      }
    }

    setIsProcessing(false);
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 font-sans">
      {/* Navigasyon Başlığı */}
      <header className="h-16 border-b border-slate-200 bg-white px-8 flex items-center justify-between shadow-sm sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 bg-indigo-600 rounded-lg flex items-center justify-center">
            <ShieldCheck className="text-white" size={18} />
          </div>
          <div>
            <h1 className="text-xl font-bold tracking-tight text-slate-900">AuraCheck <span className="text-indigo-600">AI</span></h1>
            <div className="flex items-center gap-2">
              <div className="w-1.5 h-1.5 bg-emerald-500 rounded-full animate-pulse" />
              <p className="text-[10px] text-emerald-700 font-bold uppercase tracking-wider">Mağazanızın aurasını ölçün!</p>
            </div>
          </div>
        </div>

        <nav className="flex bg-slate-100 rounded-full p-1 border border-slate-200">
          <button 
            onClick={() => setAppMode('terminal')}
            className={cn(
              "px-5 py-1.5 rounded-full text-xs font-bold transition-all flex items-center gap-2 uppercase tracking-wide",
              appMode === 'terminal' ? "bg-white text-indigo-600 shadow-sm" : "text-slate-400 hover:text-slate-600"
            )}
          >
            <Store size={14} /> Terminal
          </button>
          <button 
            onClick={() => setAppMode('dashboard')}
            className={cn(
              "px-5 py-1.5 rounded-full text-xs font-bold transition-all flex items-center gap-2 uppercase tracking-wide",
              appMode === 'dashboard' ? "bg-white text-indigo-600 shadow-sm" : "text-slate-400 hover:text-slate-600"
            )}
          >
            <LayoutDashboard size={14} /> Dashboard
          </button>
        </nav>
      </header>

      <main className="p-6">
        <AnimatePresence mode="wait">
          {appMode === 'terminal' ? (
            <motion.div 
              key="terminal"
              initial={{ opacity: 0, y: 20 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -20 }}
              className="max-w-4xl mx-auto space-y-6"
            >
              {/* Terminal Görünümü */}
              <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
                {/* Kamera Yayını */}
                <div className="md:col-span-2 relative aspect-video bg-slate-900 rounded-2xl overflow-hidden border border-slate-200 shadow-xl">
                  {!isModelLoaded && (
                    <div className="absolute inset-0 flex flex-col items-center justify-center bg-slate-900/95 z-20">
                      <RefreshCw className="animate-spin text-indigo-500 mb-4" size={32} />
                      <p className="text-xs font-mono text-indigo-400 tracking-widest">MODELS LOADING...</p>
                    </div>
                  )}
                  {error && (
                    <div className="absolute inset-0 flex items-center justify-center bg-red-900/40 z-30">
                      <p className="text-white text-sm font-medium px-4 py-2 bg-slate-900/90 rounded-lg border border-red-500/50 shadow-2xl">{error}</p>
                    </div>
                  )}
                  
                  <video 
                    ref={videoRef} 
                    autoPlay 
                    muted 
                    playsInline 
                    className="w-full h-full object-cover"
                  />
                  {capturedImage && (
                    <div className="absolute top-4 right-4 w-32 h-24 overflow-hidden rounded-2xl border border-white/30 shadow-lg bg-slate-950/70">
                      <img src={capturedImage} alt="Captured snapshot" className="w-full h-full object-cover" />
                    </div>
                  )}
                  <canvas ref={canvasRef} className="hidden" />
                  
                  <div className="absolute top-4 left-4 flex gap-2">
                    <span className={cn(
                      "px-3 py-1 rounded-lg text-[10px] font-bold tracking-widest uppercase shadow-lg text-white",
                      actionColor === 'purple' ? "bg-purple-600" : "bg-gray-600"
                    )}>
                      {actionColor === 'purple' ? 'GİRİŞ SEGMENTİ' : 'ÇIKIŞ SEGMENTİ'}
                    </span>
                    <span className="bg-slate-900/60 backdrop-blur px-3 py-1 rounded-lg text-[10px] font-bold text-white border border-white/10 flex items-center gap-2">
                      <div className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse" /> LIVE
                    </span>
                  </div>

                  <div className="absolute bottom-8 left-1/2 -translate-x-1/2">
                    <div className={cn(
                      "w-16 h-16 rounded-full flex items-center justify-center transition-all shadow-2xl scale-110",
                      isProcessing ? "bg-indigo-500 animate-pulse text-white" : "bg-indigo-600 text-white"
                    )}>
                      {isProcessing ? <RefreshCw className="animate-spin" /> : <Camera size={28} />}
                    </div>
                  </div>
                </div>

                {/* Kontrol Paneli */}
                <div className="space-y-6">
                  <div className="bg-white rounded-2xl p-6 border border-slate-200 shadow-sm">
                    <h3 className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mb-4">Otomatik Tarama</h3>
                    <div className="text-center py-8">
                      <div className="w-16 h-16 bg-indigo-50 text-indigo-600 rounded-full flex items-center justify-center mx-auto mb-4">
                        <Activity size={32} />
                      </div>
                      <p className="text-sm font-bold text-slate-700 mb-2">Sürekli Yüz Taraması</p>
                      <p className="text-xs text-slate-400">Yüz algılandığında otomatik analiz başlar</p>
                    </div>
                  </div>

                  {/* Sonuç Kartı */}
                  <div className={cn(
                    "rounded-2xl p-6 border shadow-sm min-h-[180px] flex flex-col justify-center transition-all",
                    actionColor === 'purple' ? "bg-purple-50 border-purple-200" : "bg-gray-50 border-gray-200"
                  )}>
                    <AnimatePresence mode="wait">
                      {isAnalyzing && !lastResult ? (
                        <motion.div 
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          key="analyzing"
                          className="w-full"
                        >
                          <div className="text-center space-y-4">
                            <div className="flex justify-center">
                              <div className="relative w-12 h-12">
                                <div className="absolute inset-0 bg-indigo-100 rounded-full animate-pulse" />
                                <div className="absolute inset-0 flex items-center justify-center">
                                  <RefreshCw className="w-6 h-6 text-indigo-600 animate-spin" />
                                </div>
                              </div>
                            </div>
                            <div>
                              <p className="text-indigo-600 font-bold tracking-tight text-sm uppercase">Analiz Yapılıyor...</p>
                              <p className="text-[9px] font-mono tracking-widest mt-1 text-indigo-400">PROCESSING_EMOTIONS</p>
                            </div>
                            <div className="p-3 bg-indigo-100/50 rounded-lg border border-indigo-200/50">
                              <p className="text-[9px] text-indigo-600 uppercase font-bold tracking-wide mb-2">Mutluluk Seviyesi</p>
                              <div className="flex items-center gap-2">
                                <div className="flex-1 bg-indigo-200 rounded-full h-2 overflow-hidden">
                                  <div 
                                    className="bg-indigo-600 h-full transition-all" 
                                    style={{ width: `${happinessScore}%` }} 
                                  />
                                </div>
                                <span className="text-sm font-bold text-indigo-600">{happinessScore}%</span>
                              </div>
                            </div>
                          </div>
                        </motion.div>
                      ) : lastAction && actionMessage ? (
                        <motion.div 
                          initial={{ opacity: 0, y: 10 }}
                          animate={{ opacity: 1, y: 0 }}
                          key={`${lastAction}-${actionMessage}`}
                          className="w-full"
                        >
                          <div className="text-center space-y-4">
                            <div className={cn(
                              "inline-block p-3 rounded-2xl ring-4",
                              actionColor === 'purple' 
                                ? "bg-purple-100 text-purple-600 ring-purple-100" 
                                : "bg-gray-100 text-gray-600 ring-gray-100"
                            )}>
                              <ShieldCheck size={32} />
                            </div>
                            <div>
                              <p className={cn(
                                "font-bold tracking-tight text-sm uppercase",
                                actionColor === 'purple' ? "text-purple-600" : "text-gray-600"
                              )}>
                                {actionMessage}
                              </p>
                              <p className={cn(
                                "text-[9px] font-mono tracking-widest mt-1",
                                actionColor === 'purple' ? "text-purple-400" : "text-gray-400"
                              )}>
                                {actionColor === 'purple' ? 'ENTRY_CONFIRMED' : 'EXIT_CONFIRMED'}
                              </p>
                            </div>
                            {lastResult?.record && (
                              <div className={cn(
                                "p-3 rounded-xl border",
                                actionColor === 'purple'
                                  ? "bg-purple-100 border-purple-200"
                                  : "bg-gray-100 border-gray-200"
                              )}>
                                <p className={cn(
                                  "text-[9px] uppercase font-bold tracking-wide mb-1",
                                  actionColor === 'purple' ? "text-purple-600" : "text-gray-600"
                                )}>Duygu Dönüşümü</p>
                                <div className={cn(
                                  "text-sm font-bold flex items-center justify-center gap-2",
                                  lastResult.record.change === 'improved' ? "text-emerald-600" : 
                                  lastResult.record.change === 'declined' ? "text-red-600" : "text-amber-600"
                                )}>
                                  {lastResult.record.change === 'improved' && <TrendingUp size={16}/>}
                                  {lastResult.record.change === 'declined' && <TrendingDown size={16}/>}
                                  {lastResult.record.change === 'neutral' && <Minus size={16}/>}
                                  {lastResult.record.change.toUpperCase()}
                                </div>
                              </div>
                            )}
                            {happinessScore > 0 && (
                              <div className={cn(
                                "p-3 rounded-xl border",
                                actionColor === 'purple'
                                  ? "bg-purple-100/50 border-purple-200/50"
                                  : "bg-gray-100/50 border-gray-200/50"
                              )}>
                                <p className={cn(
                                  "text-[9px] uppercase font-bold tracking-wide mb-2",
                                  actionColor === 'purple' ? "text-purple-600" : "text-gray-600"
                                )}>Mutluluk Seviyesi</p>
                                <div className="flex items-center gap-2">
                                  <div className={cn(
                                    "flex-1 rounded-full h-2 overflow-hidden",
                                    actionColor === 'purple' ? "bg-purple-200" : "bg-gray-200"
                                  )}>
                                    <div 
                                      className={cn(
                                        "h-full transition-all",
                                        actionColor === 'purple' ? "bg-purple-600" : "bg-gray-600"
                                      )} 
                                      style={{ width: `${happinessScore}%` }} 
                                    />
                                  </div>
                                  <span className={cn(
                                    "text-sm font-bold",
                                    actionColor === 'purple' ? "text-purple-600" : "text-gray-600"
                                  )}>{happinessScore}%</span>
                                </div>
                              </div>
                            )}
                          </div>
                        </motion.div>
                      ) : (
                        <div className="text-center text-slate-300 space-y-3">
                          <div className="w-12 h-12 border-2 border-slate-100 border-dashed rounded-full flex items-center justify-center mx-auto">
                            <Activity className="opacity-40" size={24} />
                          </div>
                          <p className="text-[10px] uppercase tracking-widest font-bold text-slate-400">Tarama Bekleniyor</p>
                        </div>
                      )}
                    </AnimatePresence>
                  </div>
                </div>
              </div>

              {/* Gizlilik Altbilgisi */}
              <div className="bg-emerald-50 border border-emerald-100 p-5 rounded-2xl flex items-start gap-4">
                <div className="w-8 h-8 bg-emerald-500 rounded-lg flex items-center justify-center shrink-0">
                   <ShieldCheck className="text-white" size={18} />
                </div>
                <div className="text-xs text-emerald-800 leading-relaxed">
                  <p className="font-bold text-emerald-600 mb-1 tracking-wider uppercase">KVKK & Gizlilik Protokolü v2.4</p>
                  Sistemimiz hiçbir yüz görüntüsünü kaydetmez. Görüntüler anlık olarak 128 boyutlu sayısal vektörlere dönüştürülür ve bellekten derhal silinir. Veritabanında sadece bu şifrelenmiş anonim vektörler ve duygu skorları tutulur.
                </div>
              </div>
            </motion.div>
          ) : (
            <motion.div 
              key="dashboard"
              initial={{ opacity: 0, scale: 0.98 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.98 }}
              className="space-y-6"
            >
              {/* Analitik Gösterge Paneli */}
              <div className="grid grid-cols-1 md:grid-cols-4 gap-6">
                {/* İstatistik Kartları */}
                <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm">
                  <p className="text-[10px] text-slate-400 font-bold uppercase tracking-widest mb-1">Toplam Ziyaretçi</p>
                  <p className="text-3xl font-bold italic text-slate-900">{stats?.totalVisits ?? '0'}</p>
                </div>
                <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm">
                  <p className="text-[10px] text-slate-400 font-bold uppercase tracking-widest mb-1">İçerideki Müşteri</p>
                  <p className="text-3xl font-bold italic text-slate-900">{stats?.currentOccupancy ?? '0'}</p>
                </div>
                <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm flex items-center justify-between">
                  <div>
                    <p className="text-[10px] text-emerald-600 font-bold uppercase tracking-widest mb-1">Olumlu Gelişim</p>
                    <p className="text-2xl font-bold text-emerald-700">{stats?.sentimentDistribution.improved ?? '0'}</p>
                  </div>
                  <TrendingUp className="text-emerald-500 opacity-20" size={32} />
                </div>
                <div className="bg-white border border-slate-200 p-6 rounded-2xl shadow-sm flex items-center justify-between">
                  <div>
                    <p className="text-[10px] text-red-600 font-bold uppercase tracking-widest mb-1">Olumsuz Gelişim</p>
                    <p className="text-2xl font-bold text-red-700">{stats?.sentimentDistribution.declined ?? '0'}</p>
                  </div>
                  <TrendingDown className="text-red-500 opacity-20" size={32} />
                </div>
              </div>

              <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* Değişim dağılımı Grafiği */}
                <div className="bg-white border border-slate-200 p-6 rounded-2xl h-[400px] flex flex-col shadow-sm">
                  <h3 className="text-xs font-bold text-slate-800 uppercase tracking-widest mb-6">Müşteri Duygu Dağılımı</h3>
                  <div className="flex-1">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie
                          data={[
                            { name: 'Gelişti', value: stats?.sentimentDistribution.improved ?? 0 },
                            { name: 'Kötüleşti', value: stats?.sentimentDistribution.declined ?? 0 },
                            { name: 'Nötr', value: stats?.sentimentDistribution.neutral ?? 0 },
                          ]}
                          innerRadius={80}
                          outerRadius={120}
                          paddingAngle={5}
                          dataKey="value"
                        >
                          {COLORS.map((color, index) => (
                            <Cell key={`cell-${index}`} fill={color} />
                          ))}
                        </Pie>
                        <Tooltip 
                           contentStyle={{ backgroundColor: '#fff', border: '1px solid #e2e8f0', borderRadius: '12px', fontSize: '12px' }}
                           itemStyle={{ color: '#0f172a' }}
                        />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="flex justify-center gap-8 mt-4">
                    {['Gelişti', 'Kötüleşti', 'Nötr'].map((label, idx) => (
                      <div key={label} className="flex items-center gap-2">
                        <div className="w-3 h-3 rounded-full" style={{ backgroundColor: COLORS[idx] }} />
                        <span className="text-[10px] text-slate-500 font-bold uppercase tracking-tighter">{label}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {/* Son Etkinlik Listesi */}
                <div className="bg-white border border-slate-200 p-6 rounded-2xl h-[400px] flex flex-col overflow-hidden shadow-sm">
                  <h3 className="text-xs font-bold text-slate-800 uppercase tracking-widest mb-6">Son İşlemler</h3>
                  <div className="flex-1 overflow-y-auto space-y-3 pr-2 scrollbar-hide">
                    {stats?.recentActivity.map((r: any) => (
                      <div key={r.id} className="bg-slate-50 border border-slate-100 p-4 rounded-xl flex items-center justify-between">
                        <div className="flex items-center gap-4">
                          <div className={cn(
                            "w-10 h-10 rounded-xl flex items-center justify-center",
                            r.change === 'improved' ? "bg-emerald-100 text-emerald-600" :
                            r.change === 'declined' ? "bg-red-100 text-red-600" : "bg-amber-100 text-amber-600"
                          )}>
                            {r.change === 'improved' ? <TrendingUp size={20} /> : 
                             r.change === 'declined' ? <TrendingDown size={20} /> : <Minus size={20} />}
                          </div>
                          <div>
                            <p className="text-sm font-bold text-slate-800 capitalize">{r.entrySentiment} → {r.exitSentiment}</p>
                            <p className="text-[10px] text-slate-400 font-mono">{formatTimestamp(r.exitTime)}</p>
                          </div>
                        </div>
                        <div className="text-right">
                          <p className="text-[9px] text-slate-400 uppercase font-bold tracking-tighter">SÜRE</p>
                          <p className="text-xs font-bold text-slate-700">{Math.round((r.exitTime - r.entryTime) / 60000)} dk</p>
                        </div>
                      </div>
                    ))}
                    {stats?.recentActivity.length === 0 && (
                      <div className="h-full flex flex-col items-center justify-center opacity-30 italic text-slate-400 text-sm">
                        Henüz veri işlenmedi
                      </div>
                    )}
                  </div>
                </div>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </main>
      <div className="fixed right-4 bottom-4 z-50 rounded-full bg-slate-950/90 text-white text-[11px] px-3 py-2 shadow-xl border border-white/10">
        Prod by Ayşenur Yumuşak
      </div>
    </div>
  );
}
