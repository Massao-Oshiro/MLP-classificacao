public class CamadaSaida extends Camada {
    public CamadaSaida(int numNeuronios, int numEntradas, double learningRate) {
        super(numNeuronios, numEntradas, learningRate);
        for(int i = 0; i < numNeuronios; i++) {
            neuronios.add(new NeuronioSaida(numEntradas, this.learningRate));
        }
    }

    public void softMax() {
        double sum = 0;
        double max = Double.NEGATIVE_INFINITY;

        for(Neuronio neuronio : neuronios) {
            max = Math.max(max, neuronio.getSomatorio());
        }

        for (Neuronio neuronio : neuronios) {
            sum += Math.exp(neuronio.getSomatorio() - max);
        }

        for (Neuronio neuronio : neuronios) {
            double exp = Math.exp(neuronio.getSomatorio() - max);
            neuronio.saida = exp / sum;
        }
    }

    public double[] calcularGradienteSoftMax(double[] esperados) {
        double[] saidas = getSaidas();
        double[] gradientes = new double[saidas.length];

        for(int i = 0; i < saidas.length; i++) {
            gradientes[i] = saidas[i] - esperados[i];
        }
        
        return gradientes;
    }

    @Override
    public double[] calcularGradientesParaCamadaAnterior(double[] gradientesProximaCamada) {
        double[] gradientesCamadaAnterior = new double[neuronios.get(0).numEntradas];

        for(int i = 0; i < gradientesCamadaAnterior.length; i++) {
            double soma = 0.0;
            for(int j = 0; j < numNeuronios; j++) {
                Neuronio neuronio = neuronios.get(j);
                double[] pesos = neuronio.getPesos();
                soma += gradientesProximaCamada[j] * pesos[i];
            }
            gradientesCamadaAnterior[i] = soma;
        }

        return gradientesCamadaAnterior;
    }

    @Override
    public void feedForward(double[] entradas) {
        super.feedForward(entradas);
        softMax();
    }

    @Override
    public void backPropagation(double[] entradas, double[] esperados) {
        double[] gradientes = calcularGradienteSoftMax(esperados);
        super.backPropagation(entradas, gradientes);
    }
}
