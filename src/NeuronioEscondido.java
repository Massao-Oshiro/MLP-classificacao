public class NeuronioEscondido extends Neuronio {
    private final Ativacao ativacao;

    public NeuronioEscondido(int numEntradas, Ativacao ativacao, double learningRate) {
        super(numEntradas, learningRate);
        this.ativacao = ativacao;
    }

    @Override
    public double feedForward(double[] entradas) {
        if (entradas.length != numEntradas) throw new IllegalArgumentException("o tamanho da entrada deve ser do mesmo tamanho dos pesos");

        somatorio = 0;
        for (int i = 0; i < numEntradas; i++) {
            somatorio += entradas[i] * pesos[i];
        }

        somatorio += bias;
        saida = ativacao.ativacao(somatorio);

        return saida;
    }

    @Override
    public void backPropagation(double[] entradas, double gradienteExterno) {
        if (entradas.length != numEntradas) throw new IllegalArgumentException("o tamanho da entrada deve ser do mesmo tamanho dos pesos");

        double gradienteLocal = gradienteExterno * ativacao.derivada(somatorio);

        for (int i = 0; i < numEntradas; i++) {
            pesos[i] -= learningRate * gradienteLocal * entradas[i];
        }

        bias -= learningRate * gradienteLocal;
    }

    public double calcularGradienteParaCamadaAnterior(double gradienteProximaCamada) {
        return gradienteProximaCamada * ativacao.derivada(somatorio);
    }
}
