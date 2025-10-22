import java.util.ArrayList;
import java.util.List;

public class MLP {
    private final List<Camada> camadas;
    private final int maxEpocas;

    public MLP(int numEntradas, List<CamadaConfig> camadasEscondidas,
     int numSaidas, int maxEpocas, double learningRate) {
        int entradasAtuais = numEntradas;
        this.maxEpocas = maxEpocas;
        camadas = new ArrayList<>();

        for (CamadaConfig camada : camadasEscondidas) {
            int numNeuronios = camada.getNumNeuronios();
            Ativacao ativacao = camada.getAtivacao();

            camadas.add(new CamadaEscondida(numNeuronios, entradasAtuais, ativacao, learningRate));
            entradasAtuais = numNeuronios;
        }

        camadas.add(new CamadaSaida(numSaidas, entradasAtuais, learningRate));
    }

    public double[] forward(double[] entrada) {
        double[] saidaAtual = entrada;

        for(Camada camada : camadas) {
            camada.feedForward(saidaAtual);
            saidaAtual = camada.getSaidas();
        }

        return saidaAtual;
    }

    private void backward(double[] entrada, double[] esperado) {
        List<double[]> todasEntradas = new ArrayList<>();
        double[] entradaAtual = entrada;
        todasEntradas.add(entrada);

        for(int i = 0; i < camadas.size() - 1; i++) {
            camadas.get(i).feedForward(entradaAtual);
            entradaAtual = camadas.get(i).getSaidas();
            todasEntradas.add(entradaAtual);
        }

        double[] gradientesProximaCamada = null;

        for(int i = camadas.size() - 1; i >= 0; i--) {
            Camada camada = camadas.get(i);
            double[] entradaCamada = todasEntradas.get(i);

            if(camada instanceof CamadaSaida) {
                CamadaSaida camadaSaida = (CamadaSaida) camada;
                camadaSaida.backPropagation(entradaCamada, esperado);
                double[] gradientesSaida = camadaSaida.calcularGradienteSoftMax(esperado);
                gradientesProximaCamada = camadaSaida.calcularGradientesParaCamadaAnterior(gradientesSaida);
            } else {
                CamadaEscondida camadaEscondida = (CamadaEscondida) camada;
                camadaEscondida.backPropagation(entradaCamada, gradientesProximaCamada);
                
                if (i > 0) gradientesProximaCamada = camadaEscondida.calcularGradientesParaCamadaAnterior(gradientesProximaCamada);
            }
        }
    }

    public void treinamento(double[][] entradas, int[] saidas) {
        for(int epoca = 0; epoca < maxEpocas; epoca++) {
            double erroTotal = 0;

            for(int i = 0; i < entradas.length; i++) {
                double[] predicao = forward(entradas[i]);

                double[] esperado = new double[camadas.get(camadas.size() - 1).getNumNeuronios()];
                esperado[saidas[i]] = 1.0;

                backward(entradas[i], esperado);
                
                for(int j = 0; j < predicao.length; j++) {
                    erroTotal += Math.pow(esperado[j] - predicao[j], 2);
                }
            }

            System.out.printf("Época: " + epoca + ", Erro: " + (erroTotal/entradas.length) + "\n");

            if(erroTotal / entradas.length < 0.01) break;
        }
    }

    public int prever(double[] entrada) {
        double[] saida = forward(entrada);
        int classe = 0;
        double max = saida[0];

        for(int i = 1; i < saida.length; i++) {
            if(saida[i] > max) {
                max = saida[i];
                classe = i;
            }
        }

        return classe;
    }
}
