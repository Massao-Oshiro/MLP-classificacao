public class NeuronioSaida extends Neuronio {
    public NeuronioSaida(int numEntradas, double learningRate) {
        super(numEntradas, learningRate);
    }

    @Override
    public double feedForward(double[] entradas) {
        if(entradas.length != numEntradas) throw new IllegalArgumentException("o tamanho da entrada deve ser do mesmo tamanho dos pesos");

        somatorio = 0;
        for(int i = 0; i < numEntradas; i++) {
            somatorio += entradas[i] * pesos[i];
        }

        somatorio += bias;
        saida = somatorio;

        return saida;
    }

    @Override
    public void backPropagation(double[] entradas, double gradiente) {
        for(int i = 0; i < numEntradas; i++) {
            pesos[i] -= learningRate * gradiente * entradas[i];
        }
        bias -= learningRate * gradiente;
    }
}
