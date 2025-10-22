import java.util.ArrayList;
import java.util.List;

public class Main {
    public static void main(String[] args) {
        List<CamadaConfig> camadasEscondidas = new ArrayList<>();
        camadasEscondidas.add(new CamadaConfig(4, Ativacao.RELU));
        camadasEscondidas.add(new CamadaConfig(4, Ativacao.SIGMOID));
        camadasEscondidas.add(new CamadaConfig(3, Ativacao.RELU));

        MLP mlp = new MLP(2, camadasEscondidas, 2, 100, 0.1);

        double[][] X = {
            {0, 0},
            {0, 1},
            {1, 0},
            {1, 1}
        };

        int[] y = {0, 1, 1, 1};

        mlp.treinamento(X, y);

        System.out.println("Predições OR:");
        System.out.print(mlp.prever(new double[] {0, 0}) + " ");
        System.out.print(mlp.prever(new double[] {0, 1}) + " ");
        System.out.print(mlp.prever(new double[] {1, 0}) + " ");
        System.out.println(mlp.prever(new double[] {1, 1}));
    }
}