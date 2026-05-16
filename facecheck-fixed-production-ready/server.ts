import express from "express";
import path from "path";
import cors from "cors";
import { createServer as createViteServer } from "vite";

// Tipler
interface CustomerSession {
  id: string;
  embedding: number[];
  entrySentiment: string;
  entryHappiness: number;
  timestamp: number;
}

interface SentimentRecord {
  id: string;
  entrySentiment: string;
  exitSentiment: string;
  entryTime: number;
  exitTime: number;
  entryHappiness: number;
  exitHappiness: number;
  change: string; // "improved", "declined", "neutral"
}

// Bellek içi "veritabanı" - KVKK uyumlu: Resim yok, sadece vektörler ve skorlar.
const activeSessions: CustomerSession[] = [];
const historicalRecords: SentimentRecord[] = [];

// Yardımcı: yüz eşleştirme için kosinüs benzerliği
function cosineSimilarity(vec1: number[], vec2: number[]): number {
  let dotProduct = 0;
  let mA = 0;
  let mB = 0;
  for (let i = 0; i < vec1.length; i++) {
    dotProduct += vec1[i] * vec2[i];
    mA += vec1[i] * vec1[i];
    mB += vec2[i] * vec2[i];
  }
  return dotProduct / (Math.sqrt(mA) * Math.sqrt(mB));
}

function getSentimentChange(entry: string, exit: string): string {
  const sentimentMap: Record<string, number> = {
    happy: 3,
    neutral: 2,
    surprised: 2.5,
    sad: 1,
    angry: 0,
    fearful: 0.5,
    disgusted: 0.2
  };

  const scoreEntry = sentimentMap[entry] ?? 2;
  const scoreExit = sentimentMap[exit] ?? 2;

  if (scoreExit > scoreEntry + 0.5) return "improved";
  if (scoreExit < scoreEntry - 0.5) return "declined";
  return "neutral";
}

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.use(cors());
  app.use(express.json({ limit: "10mb" }));

  // API Rotaları
  app.get("/api/health", (req, res) => {
    res.json({ status: "ok", active: activeSessions.length, history: historicalRecords.length });
  });

  // Giriş işlemi
  app.post("/api/process-entry", (req, res) => {
    const { embedding, sentiment, happinessScore, happiness } = req.body;
    if (!embedding || !sentiment) {
      return res.status(400).json({ error: "Missing landing data" });
    }

    const sessionId = `cust_${Date.now()}_${Math.random().toString(36).substr(2, 5)}`;
    const happinessLevel = happiness || Math.round((happinessScore || 0) * 100);
    
    activeSessions.push({
      id: sessionId,
      embedding,
      entrySentiment: sentiment,
      entryHappiness: happinessLevel,
      timestamp: Date.now()
    });

    res.json({ success: true, sessionId, happiness: happinessLevel });
  });

  // Çıkış işlemi ve yeniden tanımlama
  app.post("/api/process-exit", (req, res) => {
    const { embedding, sentiment, happinessScore, happiness } = req.body;
    if (!embedding || !sentiment) {
      return res.status(400).json({ error: "Missing exit data" });
    }

    // Aktif oturumlarda en iyi eşleşmeyi bul
    let bestMatchIndex = -1;
    let maxSimilarity = -1;
    const SIMILARITY_THRESHOLD = 0.85; // Yüksek kaliteli gömme için standart eşik

    for (let i = 0; i < activeSessions.length; i++) {
      const sim = cosineSimilarity(embedding, activeSessions[i].embedding);
      if (sim > SIMILARITY_THRESHOLD && sim > maxSimilarity) {
        maxSimilarity = sim;
        bestMatchIndex = i;
      }
    }

    if (bestMatchIndex === -1) {
      return res.status(404).json({ error: "Customer match not found" });
    }

    const matchedSession = activeSessions.splice(bestMatchIndex, 1)[0];
    const happinessLevel = happiness || Math.round((happinessScore || 0) * 100);
    
    const record: SentimentRecord = {
      id: matchedSession.id,
      entrySentiment: matchedSession.entrySentiment,
      exitSentiment: sentiment,
      entryTime: matchedSession.timestamp,
      exitTime: Date.now(),
      entryHappiness: matchedSession.entryHappiness,
      exitHappiness: happinessLevel,
      change: getSentimentChange(matchedSession.entrySentiment, sentiment)
    };

    historicalRecords.push(record);
    res.json({ success: true, record, happiness: happinessLevel });
  });

  // Gösterge Paneli İstatistikleri
  app.get("/api/dashboard-stats", (req, res) => {
    // Temel toplama
    const stats = {
      totalVisits: historicalRecords.length,
      currentOccupancy: activeSessions.length,
      sentimentDistribution: {
        improved: historicalRecords.filter(r => r.change === "improved").length,
        declined: historicalRecords.filter(r => r.change === "declined").length,
        neutral: historicalRecords.filter(r => r.change === "neutral").length,
      },
      recentActivity: historicalRecords.slice(-10).reverse()
    };
    res.json(stats);
  });

  // Geliştirme için Vite ara yazılımı
  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    // Üretimde statik sunum
    const distPath = path.join(process.cwd(), "dist");
    app.use(express.static(distPath));
    app.get("*", (req, res) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Sentinel Server running on http://localhost:${PORT}`);
  });
}

startServer().catch(console.error);
