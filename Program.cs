using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using PaddleOcrPort;
using Tokenizers.HuggingFace.Tokenizer;
using System.Text.Json;
using System.Diagnostics;

var process = Process.GetCurrentProcess();
var totalTimer = Stopwatch.StartNew();

const int MaxLen = 256;  

Console.WriteLine("Available ONNX providers: " +
                  string.Join(", ", OrtEnv.Instance().GetAvailableProviders()));

// =====================================
// 1. Initialize OCR (CPU, local models)
// =====================================
using var cuda = new OrtCUDAProviderOptions();
var options = new SessionOptions();
// options.AppendExecutionProvider_CUDA(cuda);


// var backend = new OnnxOcrBackend(
//     "models/det/inference.onnx",
//     new()
//     {
//         ["ar"] = new("models/ar_rec/inference.onnx", "models/ar_dict.txt"),
//         ["fr"] = new("models/latin_rec/inference.onnx", "models/latin_dict.txt"),
   
//     },
//     options
// );

// backend.DetMaxSide = 1280;

var backend = new RapidOcrBackend(
    detPath: "models/det/inference.onnx",
    langs: new()
    {
        ["ar"] = new("models/ar_rec/inference.onnx", "models/ar_dict.txt"),
        ["fr"] = new("models/latin_rec/inference.onnx", "models/latin_dict.txt"),
    });

PaddleOcr.Backend = backend;

// =====================================
// 2. Extract text from image
// =====================================

string imagePath = args[0];

var sw = Stopwatch.StartNew();
string ocrText = PaddleOcr.PaddleExtractMerged(imagePath);
sw.Stop();
Console.WriteLine($"OCR Time: {sw.ElapsedMilliseconds} ms");

Console.WriteLine("OCR Text:");
Console.WriteLine(ocrText);

sw.Restart();
string message = TextPreprocessor.PreprocessText(
    ocrText, stripEmoji: true,
    maskNumbers: false, lowercase: true
);
sw.Stop();
Console.WriteLine($"Preprocessing Time: {sw.ElapsedMilliseconds} ms");

Console.WriteLine("\nCleaned Text:");
Console.WriteLine(message);

if (string.IsNullOrWhiteSpace(message))
{
    Console.WriteLine("No text detected after preprocessing.");
    return;
}

// =====================================
// 3. Initialize classification model
// =====================================

using var session = new InferenceSession("models/onnx/model.onnx");

var tokenizer = Tokenizer.FromFile("models/onnx/tokenizer.json");

using var config = JsonDocument.Parse(
    File.ReadAllText("models/onnx/config.json")
);

var labels = config.RootElement
    .GetProperty("id2label")
    .EnumerateObject()
    .OrderBy(p => int.Parse(p.Name))        // numeric order, not file order
    .Select(p => p.Value.GetString()!)
    .ToArray();

// =====================================
// 4. Tokenize (truncate like Python)
// =====================================

var encoding = tokenizer.Encode(
    message,
    true,
    includeTypeIds: false,
    includeAttentionMask: true
).First();

var idList = encoding.Ids.Select(x => (long)x).ToList();
if (idList.Count > MaxLen)
    idList = idList.Take(MaxLen - 1).Append(idList[^1]).ToList();   // keep the final </s>
var maskList = Enumerable.Repeat(1L, idList.Count).ToList();

// =====================================
// 5. Create input tensors
// =====================================

var inputIds = new DenseTensor<long>(idList.ToArray(), new[] { 1, idList.Count });
var attentionMask = new DenseTensor<long>(maskList.ToArray(), new[] { 1, maskList.Count });

// =====================================
// 6. Run classification
// =====================================

var inputs = new[]
{
    NamedOnnxValue.CreateFromTensor("input_ids", inputIds),
    NamedOnnxValue.CreateFromTensor("attention_mask", attentionMask)
};

sw.Restart();
using var results = session.Run(inputs);
sw.Stop();
Console.WriteLine($"Inference Time: {sw.ElapsedMilliseconds} ms");

// =====================================
// 7. Get prediction
// =====================================

var logits = results.First().AsEnumerable<float>().ToArray();
int predictedClass = Array.IndexOf(logits, logits.Max());
float[] probabilities = Softmax(logits);

Console.WriteLine("\nClassification Result:");
Console.WriteLine($"Prediction: {labels[predictedClass]}");
Console.WriteLine($"Confidence: {probabilities[predictedClass]:P2}");

// =============== Monitor ===============

totalTimer.Stop();
process.Refresh();

Console.WriteLine("\n===== PERFORMANCE =====");
Console.WriteLine($"Total Time: {totalTimer.ElapsedMilliseconds} ms");
Console.WriteLine($"RAM: {process.WorkingSet64 / 1024 / 1024} MB");
Console.WriteLine($"Peak RAM: {process.PeakWorkingSet64 / 1024 / 1024} MB");
Console.WriteLine($"CPU Time: {process.TotalProcessorTime.TotalSeconds:F2} seconds");

// =====================================
// Softmax
// =====================================

static float[] Softmax(float[] logits)
{
    float max = logits.Max();
    var exp = logits.Select(x => MathF.Exp(x - max)).ToArray();
    float sum = exp.Sum();
    return exp.Select(x => x / sum).ToArray();
}