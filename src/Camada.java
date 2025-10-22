import java.util.ArrayList;
import java.util.List;

public class Camada {
    protected final List<Neuronio> neuronios;
    protected final int numNeuronios;
    protected final double learningRate;
    protected final int numEntradas;

    public Camada(int numNeuronios, int numEntradas, double learningRate) {
        this.numNeuronios = numNeuronios;
        this.learningRate = learningRate;
        this.numEntradas = numEntradas;
        neuronios = new ArrayList<>();
    }

    public void feedForward(double[] entradas) {
        for(Neuronio neuronio : neuronios) {
            neuronio.feedForward(entradas);
        }
    }

    public void backPropagation(double[] entradas, double[] gradientes) {
        if (gradientes.length != numNeuronios) throw new IllegalArgumentException("tamanho do gradiente incompatível com o número de neurônios");

        for(int i = 0; i < numNeuronios; i++) {
            neuronios.get(i).backPropagation(entradas, gradientes[i]);
        }
    }

    public double[] calcularGradientesParaCamadaAnterior(double[] gradientesProximaCamada) {
        double[] gradientes = new double[neuronios.get(0).numEntradas];

        for(int i = 0; i < numNeuronios; i++) {
            NeuronioEscondido neuronio = (NeuronioEscondido) neuronios.get(i);
            double[] pesos = neuronio.getPesos();

            for(int j = 0; j < numNeuronios; j++) {
                gradientes[j] += gradientesProximaCamada[i] * pesos[j] * neuronio.calcularGradienteParaCamadaAnterior(1);
            }
        }

        return gradientes;
    }

    public int getNumNeuronios() { return numNeuronios; }

    public double[] getSaidas() {
        double[] saidas = new double[numNeuronios];
        for(int i = 0; i < numNeuronios; i++) {
            saidas[i] = neuronios.get(i).getSaida();
        }

        return saidas;
    }

    public double[] getSomatorios() {
        double[] somatorios = new double[neuronios.size()];
        for(int i = 0; i < numNeuronios; i++) {
            somatorios[i] = neuronios.get(i).getSomatorio();
        }

        return somatorios;
    }
}
