import java.io.*;
import java.util.*;
import edu.stanford.nlp.coref.CorefCoreAnnotations;
import edu.stanford.nlp.coref.data.CorefChain;
import edu.stanford.nlp.ling.CoreAnnotations.SentencesAnnotation;
import edu.stanford.nlp.ling.IndexedWord;
import edu.stanford.nlp.pipeline.Annotation;
import edu.stanford.nlp.pipeline.StanfordCoreNLP;
import edu.stanford.nlp.semgraph.SemanticGraph;
import edu.stanford.nlp.semgraph.SemanticGraphCoreAnnotations.EnhancedPlusPlusDependenciesAnnotation;
import edu.stanford.nlp.semgraph.SemanticGraphEdge;
import edu.stanford.nlp.util.CoreMap;
import edu.stanford.nlp.util.IntPair;
import edu.stanford.nlp.util.PropertiesUtils;

/** Line-based bridge: reads one sentence per line on stdin and prints one JSON object per
 * line with the enhanced++ dependency graph and coreference chains, using exactly the
 * pipeline configuration of GKR's StanfordParser. */
public class GKRCoreNLPBridge {
    static String q(String s) {
        StringBuilder b = new StringBuilder("\"");
        for (char c : s.toCharArray()) {
            if (c == '"' || c == '\\') b.append('\\').append(c);
            else if (c < 0x20) b.append(String.format("\\u%04x", (int) c));
            else b.append(c);
        }
        return b.append('"').toString();
    }
    static String key(IndexedWord w) { return w.index() + "." + w.copyCount(); }

    public static void main(String[] args) throws IOException {
        StanfordCoreNLP pipeline = new StanfordCoreNLP(PropertiesUtils.asProperties(
            "annotators", "tokenize,ssplit,pos,lemma,ner,depparse,parse,coref",
            "depparse.extradependencies", "MAXIMAL",
            "tokenize.language", "en",
            "ner.applyFineGrained", "false"));
        BufferedReader in = new BufferedReader(new InputStreamReader(System.in, "UTF-8"));
        PrintStream out = new PrintStream(new FileOutputStream(FileDescriptor.out), true, "UTF-8");
        System.out.println("READY");
        String line;
        while ((line = in.readLine()) != null) {
            try {
                Annotation doc = new Annotation(line.length() == 1 ? line : line.replaceFirst("[.!?]$", ""));
                pipeline.annotate(doc);
                CoreMap sent = doc.get(SentencesAnnotation.class).get(0);
                SemanticGraph g = sent.get(EnhancedPlusPlusDependenciesAnnotation.class);
                StringBuilder sb = new StringBuilder("{\"tokens\":[");
                boolean first = true;
                for (IndexedWord w : g.vertexListSorted()) {
                    if (!first) sb.append(',');
                    first = false;
                    sb.append("{\"key\":").append(q(key(w))).append(",\"index\":").append(w.index())
                      .append(",\"copy\":").append(w.copyCount()).append(",\"word\":").append(q(w.originalText()))
                      .append(",\"lemma\":").append(q(w.lemma())).append(",\"tag\":").append(q(w.tag())).append('}');
                }
                sb.append("],\"edges\":[");
                first = true;
                for (IndexedWord w : g.vertexListSorted()) {
                    for (SemanticGraphEdge e : g.outgoingEdgeList(w)) {
                        String rel = e.getRelation().getShortName();
                        if (e.getRelation().getSpecific() != null) rel += ":" + e.getRelation().getSpecific();
                        if (!first) sb.append(',');
                        first = false;
                        sb.append("{\"gov\":").append(q(key(e.getGovernor()))).append(",\"dep\":")
                          .append(q(key(e.getDependent()))).append(",\"rel\":").append(q(rel)).append('}');
                    }
                }
                sb.append("],\"root\":").append(q(key(g.getFirstRoot()))).append(",\"coref\":[");
                first = true;
                for (CorefChain cc : doc.get(CorefCoreAnnotations.CorefChainAnnotation.class).values()) {
                    if (!first) sb.append(',');
                    first = false;
                    sb.append('[');
                    boolean f2 = true;
                    for (IntPair k : cc.getMentionMap().keySet()) {
                        if (!f2) sb.append(',');
                        f2 = false;
                        sb.append(k.getTarget());
                    }
                    sb.append(']');
                }
                sb.append("]}");
                out.println(sb);
            } catch (Exception ex) {
                out.println("{\"error\":" + q(String.valueOf(ex)) + "}");
            }
        }
    }
}
