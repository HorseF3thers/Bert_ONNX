using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
public class BertResumeClassifier
{
    private InferenceSession _session;
    private Dictionary<string, int> _vocab;
    private int _maxLength = 256;

    //BERT special tokens
    private const int CLS_TOKEN_ID = 101;
    private const int SEP_TOKEN_ID = 102;
    private const int PAD_TOKEN_ID = 0;

    public BertResumeClassifier(string modelPath, string vocabPath)
    {
        _session = new InferenceSession(modelPath);
        _vocab = LoadVocabulary(vocabPath);
    }

    public int Predict(string resumeText)
    {
        //tokenize the input text
        var (inputIds, attentionMask) = TokenizeText(resumeText);

        //create input tensors
        var inputIdsTensor = new DenseTensor<long>(inputIds, new[] { 1, _maxLength });
        var attentionMaskTensor = new DenseTensor<long>(attentionMask, new[] { 1, _maxLength });

        //create input container
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMaskTensor)
        };

        //run inference
        using var results = _session.Run(inputs);

        //get logits output
        var logits = results.First().AsEnumerable<float>().ToArray();

        //get predicted class
        int predictedClass = Array.IndexOf(logits, logits.Max());

        return predictedClass;
    }

    public (int predictedClass, float[] probabilities) PredictWithProbabilities(string resumeText)
    {
        var (inputIds, attentionMask) = TokenizeText(resumeText);

        var inputIdsTensor = new DenseTensor<long>(inputIds, new[] { 1, _maxLength });
        var attentionMaskTensor = new DenseTensor<long>(attentionMask, new[] { 1, _maxLength });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input_ids", inputIdsTensor),
            NamedOnnxValue.CreateFromTensor("attention_mask", attentionMaskTensor)
        };

        using var results = _session.Run(inputs);
        var logits = results.First().AsEnumerable<float>().ToArray();

        //apply softmax to get probabilities
        var probabilities = Softmax(logits);
        int predictedClass = Array.IndexOf(probabilities, probabilities.Max());

        return (predictedClass, probabilities);
    }

    private (long[] inputIds, long[] attentionMask) TokenizeText(string text)
    {
        //convert to lowercase
        text = text.ToLower();

        //whitespace tokenization
        var tokens = text.Split(new[] { ' ', '\t', '\n', '\r' },
            StringSplitOptions.RemoveEmptyEntries);

        var inputIds = new List<long> { CLS_TOKEN_ID };

        //convert tokens to IDs
        foreach (var token in tokens)
        {
            if (_vocab.TryGetValue(token, out int tokenId))
            {
                inputIds.Add(tokenId);
            }
            else
            {
                inputIds.Add(_vocab.GetValueOrDefault("[UNK]", 100));
            }

            if (inputIds.Count >= _maxLength - 1)
                break;
        }

        inputIds.Add(SEP_TOKEN_ID);

        //create attention mask (1 for real tokens, 0 for padding)
        var attentionMask = Enumerable.Repeat(1L, inputIds.Count).ToList();

        //pad to max length
        while (inputIds.Count < _maxLength)
        {
            inputIds.Add(PAD_TOKEN_ID);
            attentionMask.Add(0);
        }

        return (inputIds.ToArray(), attentionMask.ToArray());
    }

    private Dictionary<string, int> LoadVocabulary(string vocabPath)
    {
        var vocab = new Dictionary<string, int>();
        var lines = System.IO.File.ReadAllLines(vocabPath);

        for (int i = 0; i < lines.Length; i++)
        {
            vocab[lines[i].Trim()] = i;
        }

        return vocab;
    }

    private float[] Softmax(float[] logits)
    {
        var max = logits.Max();
        var exp = logits.Select(x => Math.Exp(x - max)).ToArray();
        var sum = exp.Sum();
        return exp.Select(x => (float)(x / sum)).ToArray();
    }

    public void Dispose()
    {
        _session?.Dispose();
    }
}

//example
class Program
{
    static void Main(string[] args)
    {
        //category labels, can probably load them from the json I added
        var categories = new[]
        {
            "ACCOUNTANT",
            "ADVOCATE",
            "AGRICULTURE",
            "APPAREL",
            "ARTS",
            "AUTOMOBILE",
            "AVIATION",
            "BANKING",
            "BPO",
            "BUSINESS-DEVELOPMENT",
            "CHEF",
            "CONSTRUCTION",
            "CONSULTANT",
            "DESIGNER",
            "DIGITAL-MEDIA",
            "ENGINEERING",
            "FINANCE",
            "FITNESS",
            "HEALTHCARE",
            "HR",
            "INFORMATION-TECHNOLOGY",
            "PUBLIC-RELATIONS",
            "SALES",
            "TEACHER"
        };
        var classifier = new BertResumeClassifier(
            "bert_resume_classifier.onnx",
            "vocab.txt"
        );

        string resumeText = "         SUBSTITUTE TEACHER         Skills        Outlook, Excel, Word, PowerPoint, QuickBooks and OneNote            Experience     09/2016   to   Current     Substitute Teacher    Company Name   ï¼\u008d   City  ,   State      Design learning environment to meet educational development objectives.  Responsible for classroom schedule, subject matter, selection of materials and media, development of learning activities and documentation of plans.  Establish positive relationships with students, parents, fellow teachers and school administrators/staff.  Provide regular feedback to parents regarding work and behavior in class.         09/2015   to   04/2016     Maintenance Technician    Company Name   ï¼\u008d   City  ,   State      Managed 100+ lots and ensured maintenance requests were fulfilled in a timely matter.  Maintained electrical, plumbing and landscaping.  Informed management of potentially dangerous electrical equipment and faulty instrumentation.  Recommended new equipment and maintenance procedures to the facility manager.         04/2012   to   06/2014     Sales Associate    Company Name   ï¼\u008d   City  ,   State      Enthusiastically conversed with customers about purchase needs and available products.  Inquired about buying experience, item preferences and future purchases.  Tracked inventory and prepared for promotions by setting up displays, adding signage, and retagging merchandise.  Recommended appropriate items and direct or lead customers to selections.          Education and Training          Bachelor of Arts  :   Business Administration Management    Eastern Oregon University   ï¼\u008d   City  ,   State      Business Administration Management        Skills    buying experience, documentation, inventory, selection of materials, Excel, Outlook, PowerPoint, Word, plumbing, QuickBooks     \r\n";
        var (predictedClass, probabilities) = classifier.PredictWithProbabilities(resumeText);
        Console.WriteLine(resumeText);
        Console.WriteLine($"Predicted Category: {categories[predictedClass]}");
        Console.WriteLine($"Confidence: {probabilities[predictedClass]:P2}");

        Console.WriteLine("\nTop 3 predictions:");
        var topPredictions = probabilities
            .Select((prob, idx) => (Category: categories[idx], Probability: prob))
            .OrderByDescending(x => x.Probability)
            .Take(3);

        foreach (var pred in topPredictions)
        {
            Console.WriteLine($"  {pred.Category}: {pred.Probability:P2}");
        }

        classifier.Dispose();
    }
}